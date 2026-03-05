import torch
import clip
from PIL import Image
import torch.nn.functional as F
from torch import nn
from torchvision import transforms
import os
from tqdm import tqdm
# from blipmodels import blip_decoder
import argparse
import json
from datasets import load_dataset
import io

# NEW: make BLIP optional (repo may have empty/truncated blipmodels/vit.py)
try:
    from blipmodels import blip_decoder  # type: ignore
except Exception as _blip_import_err:
    blip_decoder = None  # type: ignore
    _BLIP_IMPORT_ERROR = _blip_import_err
else:
    _BLIP_IMPORT_ERROR = None

# NEW: tolerate truncated images and fix EXIF orientation
from PIL import ImageFile, ImageOps
ImageFile.LOAD_TRUNCATED_IMAGES = True


class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size_list, num_classes):
        super(NeuralNet, self).__init__()
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(input_size, hidden_size_list[0])
        self.fc2 = nn.Linear(hidden_size_list[0], hidden_size_list[1])
        self.fc3 = nn.Linear(hidden_size_list[1], num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = F.relu(out)
        out = self.dropout2(out)
        out = self.fc2(out)
        out = F.relu(out)
        out = self.fc3(out)
        return out

def _safe_open_image_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def _load_image_any(value) -> Image.Image:
    """Load an image from HF datasets representations."""
    if value is None:
        raise ValueError("Image value is None")

    if isinstance(value, Image.Image):
        return value

    if isinstance(value, dict):
        b = value.get("bytes")
        p = value.get("path")
        if b is not None:
            return Image.open(io.BytesIO(b))
        if p is not None:
            return _safe_open_image_rgb(p)
        for _, v in value.items():
            if isinstance(v, (bytes, bytearray, memoryview)):
                return Image.open(io.BytesIO(bytes(v)))
        raise ValueError(f"Unsupported image dict format: keys={list(value.keys())}")

    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(value)))

    if isinstance(value, str):
        return _safe_open_image_rgb(value)

    if hasattr(value, "tobytes"):
        try:
            return Image.open(io.BytesIO(value.tobytes()))
        except Exception:
            pass

    raise ValueError(f"Unsupported image type: {type(value)}")


def _pick_first_existing_field(example: dict, candidates: list) -> str:
    for c in candidates:
        if c in example and example.get(c) is not None:
            return c
    return candidates[0] if candidates else "image"


def load_json_manifest_records(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload["records"]
    if isinstance(payload, list):
        return payload
    raise ValueError("JSON manifest must be a list or a dict with key 'records'")


def iter_examples_from_json_manifest(
    json_path: str,
    *,
    subset: int = None,
    reverse: bool = False,
    expected_label: int = 1,
    # HF fallback
    hf_dataset: str = None,
    hf_config: str = None,
    hf_split: str = "train",
    hf_image_field: str = "image",
    hf_no_streaming: bool = False,
):
    """Yield dicts like dataset examples: {'image': PIL.Image, 'label': int, 'id': str}."""
    records = load_json_manifest_records(json_path)

    if reverse:
        records = list(reversed(records))

    if subset is not None:
        records = records[:subset]

    base_dir = os.path.dirname(os.path.abspath(json_path))

    hf_ds = None
    if hf_dataset is not None:
        hf_ds = load_dataset(
            hf_dataset,
            hf_config,
            split=hf_split,
            streaming=not hf_no_streaming,
        )

    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue

        identifier = str(rec.get("id", rec.get("index", i)))

        # label: record label -> expected_label
        label = rec.get("label", None)
        if label is None:
            label = expected_label

        # 1) local path
        img_path = None
        img_obj = rec.get("image")
        if isinstance(img_obj, dict) and img_obj.get("path"):
            img_path = img_obj.get("path")
        if not img_path:
            for k in ("path", "image_path", "filename", "file"):
                if rec.get(k):
                    img_path = rec[k]
                    break

        pil_img = None
        if img_path:
            p_abs = img_path if os.path.isabs(img_path) else os.path.join(base_dir, img_path)
            if os.path.exists(p_abs):
                pil_img = _safe_open_image_rgb(p_abs)
            elif os.path.exists(img_path):
                pil_img = _safe_open_image_rgb(img_path)

        # 2) HF fallback
        if pil_img is None and hf_ds is not None and rec.get("index") is not None:
            idx = int(rec["index"])
            if hf_no_streaming:
                ex = hf_ds[idx]
            else:
                ex = None
                for j, e in enumerate(hf_ds):
                    if j == idx:
                        ex = e
                        break
                if ex is None:
                    continue

            field = hf_image_field
            if field not in ex or ex.get(field) is None:
                field = _pick_first_existing_field(ex, [hf_image_field, "png", "jpg", "image", "img"])

            pil_img = _load_image_any(ex.get(field)).convert("RGB")
            if "label" in ex and rec.get("label") is None:
                try:
                    label = int(ex.get("label"))
                except Exception:
                    pass

        if pil_img is None:
            continue

        yield {"image": pil_img.convert("RGB"), "label": int(label), "id": identifier}


def preprocess_image(img_path, preprocess, image_size=224):
    img = _safe_open_image_rgb(img_path)
    img = img.resize((image_size, image_size))
    return preprocess(img)

def process_dataset(
    dataset_name,
    split,
    model,
    linear,
    blip,
    preprocess,
    tform,
    device,
    max_samples=None,
    filter_label=None,
    reverse=False,
    # NEW
    input_json: str = None,
    json_expected_label: int = 1,
    json_hf_dataset: str = None,
    json_hf_config: str = None,
    json_hf_split: str = "train",
    json_image_field: str = "image",
    json_no_streaming: bool = False,
):
    """Process images from a HF dataset (streaming) or from a JSON manifest."""

    if input_json is not None:
        print(f"Loading samples from JSON manifest: {input_json}")
        dataset_iter = iter_examples_from_json_manifest(
            input_json,
            subset=max_samples,
            reverse=reverse,
            expected_label=json_expected_label,
            hf_dataset=json_hf_dataset,
            hf_config=json_hf_config,
            hf_split=json_hf_split,
            hf_image_field=json_image_field,
            hf_no_streaming=json_no_streaming,
        )
        total_to_process = max_samples
    else:
        print(f"Loading dataset '{dataset_name}' in streaming mode (split: {split})...")

        try:
            dataset = load_dataset(dataset_name, split=split, streaming=True)
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None

        # If reverse is True and max_samples is set, collect samples first
        if reverse and max_samples:
            print("Collecting samples for reverse order...")
            all_samples = []
            for idx, example in enumerate(dataset):
                if filter_label is not None and 'label' in example:
                    if example['label'] != filter_label:
                        continue
                all_samples.append(example)
                if len(all_samples) >= max_samples * 2:
                    break

            if len(all_samples) > max_samples:
                all_samples = all_samples[-max_samples:]

            dataset_iter = iter(all_samples)
            total_to_process = len(all_samples)
        else:
            dataset_iter = iter(dataset)
            total_to_process = max_samples

    correct = 0
    total = 0
    errors = []
    misclassified = []

    pbar = tqdm(desc="Processing images", total=total_to_process)

    for idx, example in enumerate(dataset_iter):
        if max_samples is not None and total >= max_samples:
            break

        try:
            # Filter by label if specified (dataset mode only)
            if input_json is None and filter_label is not None and 'label' in example:
                if example['label'] != filter_label:
                    continue

            # Get image
            if 'image' in example:
                img = example['image']
            elif 'img' in example:
                img = example['img']
            else:
                img = None
                for _, value in example.items():
                    if isinstance(value, Image.Image):
                        img = value
                        break
                if img is None:
                    continue

            img = _load_image_any(img).convert('RGB') if not isinstance(img, Image.Image) else img.convert('RGB')

            # Get label
            true_label = example.get('label', filter_label if filter_label is not None else 1)
            if input_json is not None:
                # JSON mode: by default, trust JSON label/expected label
                true_label = example.get('label', json_expected_label)

            # Get image ID
            image_id = example.get('id', example.get('image_id', f'img_{idx}'))

            # BLIP caption (optional)
            caption_list = [""]
            if blip is not None:
                img_tensor = tform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    caption = blip.generate(img_tensor, sample=False, num_beams=3, max_length=60, min_length=5)
                caption_list = list(caption) if isinstance(caption, (list, tuple)) else [str(caption)]

            text = clip.tokenize(caption_list, truncate=True).to(device)

            with torch.no_grad():
                image_tensor = preprocess(img).unsqueeze(0).to(device)
                image_features = model.encode_image(image_tensor)
                text_features = model.encode_text(text)

                emb = torch.cat((image_features, text_features), 1)
                output = linear(emb.float())
                predict = output.argmax(1).item()

                if int(predict) == int(true_label):
                    correct += 1
                else:
                    misclassified.append(str(image_id))
                total += 1
                pbar.update(1)

        except Exception as e:
            errors.append((f'sample_{idx}', str(e)))
            # still advance pbar so totals match attempted
            pbar.update(1)
            continue

    pbar.close()

    accuracy = correct / total if total > 0 else 0

    return {
        'total_tested': total,
        'correctly_classified': correct,
        'misclassified_count': len(misclassified),
        'accuracy': accuracy,
        'misclassified_files': misclassified,
        'errors': len(errors),
        'error_details': errors[:10]
    }


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='Test FAKE image detection accuracy')
    parser.add_argument('--subset', type=int, default=None,
                        help='Number of images to test (default: all images)')
    parser.add_argument('--dir', type=str, default=None,
                        help='Directory containing images to test (for local files)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='HuggingFace dataset name (e.g., Hemg/AI-Generated-vs-Real-Images-Datasets)')
    parser.add_argument('--split', type=str, default='train',
                        help='Dataset split to use (default: train)')
    parser.add_argument('--filter_label', type=int, default=None, choices=[0, 1],
                        help='Filter images by label: 0 for REAL, 1 for FAKE/AI-Generated')
    parser.add_argument('--reverse', '-r', action='store_true',
                        help='Take last subset images instead of first')

    # NEW: JSON manifest input (overrides --dataset/--dir)
    parser.add_argument('--input_json', type=str, default=None,
                        help='Path to a JSON manifest. If set, evaluate images from this manifest (with optional HF fallback).')
    parser.add_argument('--json_expected_label', type=int, default=1, choices=[0, 1],
                        help='Expected label for JSON inputs when record label is missing (default: 1=FAKE).')
    parser.add_argument('--json_hf_dataset', type=str, default=None,
                        help='(JSON mode) HF dataset name used as fallback by record index.')
    parser.add_argument('--json_hf_config', type=str, default=None,
                        help='(JSON mode) Optional HF config/subset name.')
    parser.add_argument('--json_hf_split', type=str, default='train',
                        help='(JSON mode) HF split for fallback (default: train).')
    parser.add_argument('--json_image_field', type=str, default='image',
                        help='(JSON mode) Image field name (default: image; dragon often uses png/jpg).')
    parser.add_argument('--json_no_streaming', action='store_true',
                        help='(JSON mode) Use non-streaming HF mode (recommended for random access by index).')

    # NEW: allow running without BLIP (helpful if BLIP vit.py is empty)
    parser.add_argument('--no_blip', action='store_true',
                        help='Disable BLIP captioning (use empty caption).')

    # NEW: optional checkpoint paths
    parser.add_argument('--finetune_path', type=str, default='finetune_clip.pt',
                        help='Path to finetuned CLIP checkpoint (default: finetune_clip.pt).')
    parser.add_argument('--linear_path', type=str, default='clip_linear.pt',
                        help='Path to linear classifier checkpoint (default: clip_linear.pt).')

    args = parser.parse_args()

    # Validate arguments
    sources = [args.input_json is not None, args.dir is not None, args.dataset is not None]
    if sum(sources) == 0:
        args.dir = '../Datasets/archive/test/FAKE'
        print(f"No input specified, using default directory: {args.dir}")

    if args.input_json is not None and (args.dir is not None or args.dataset is not None):
        print("Error: Cannot specify --input_json together with --dir or --dataset. Choose one.")
        return

    if args.dir is not None and args.dataset is not None:
        print("Error: Cannot specify both --dir and --dataset. Choose one.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load CLIP
    print("Loading CLIP model...")
    _, preprocess = clip.load("ViT-B/32", device=device)

    # Load BLIP (optional)
    blip = None
    if not args.no_blip:
        if blip_decoder is None:
            print("BLIP requested but could not be imported. Falling back to --no_blip.")
            print(f"BLIP import error: {_BLIP_IMPORT_ERROR}")
            args.no_blip = True
        else:
            print("Loading BLIP model...")
            image_size = 224
            blip_url = 'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_capfilt_large.pth'
            blip = blip_decoder(pretrained=blip_url, image_size=image_size, vit='base')
            blip.eval()
            blip = blip.to(device)

    if args.no_blip:
        print("BLIP disabled (--no_blip). Using empty captions.")

    # Load fine-tuned models (robust)
    print("Loading fine-tuned CLIP model...")
    model = None
    if os.path.exists(args.finetune_path) and os.path.getsize(args.finetune_path) > 0:
        model = torch.load(args.finetune_path, map_location=device)
        model.eval()
        model = model.to(device)
    else:
        print(f"Warning: '{args.finetune_path}' missing or empty. Using base CLIP weights returned by clip.load.")
        model, _ = clip.load("ViT-B/32", device=device)

    print("Loading linear classifier...")
    if not (os.path.exists(args.linear_path) and os.path.getsize(args.linear_path) > 0):
        raise FileNotFoundError(
            f"Linear classifier checkpoint '{args.linear_path}' is missing or empty. "
            "You need a trained classifier to run this script."
        )
    linear = torch.load(args.linear_path, map_location=device)
    linear.eval()
    linear = linear.to(device)

    # Transform for BLIP
    image_size = 224
    tform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])

    # Process based on input mode
    if args.dataset is not None or args.input_json is not None:
        print(f"\n{'='*60}")
        if args.input_json is not None:
            print(f"Processing JSON manifest: {args.input_json}")
            print(f"Expected label (when missing): {args.json_expected_label}")
            print(f"HF fallback dataset: {args.json_hf_dataset}")
            print(f"HF fallback config: {args.json_hf_config}")
            print(f"HF fallback split: {args.json_hf_split}")
            print(f"HF image field: {args.json_image_field}")
            print(f"HF mode: {'non-streaming' if args.json_no_streaming else 'streaming'}")
        else:
            print(f"Processing dataset: {args.dataset}")
            print(f"Split: {args.split}")
            print(f"Filter label: {args.filter_label if args.filter_label is not None else 'None (all labels)'}")

        print(f"Max samples: {args.subset if args.subset else 'All'}")
        print(f"Order: {'Reverse (last samples)' if args.reverse else 'Forward (first samples)'}")
        print(f"BLIP: {'disabled' if args.no_blip else 'enabled'}")
        print(f"{'='*60}\n")

        results = process_dataset(
            args.dataset,
            args.split,
            model,
            linear,
            blip,
            preprocess,
            tform,
            device,
            max_samples=args.subset,
            filter_label=args.filter_label,
            reverse=args.reverse,
            input_json=args.input_json,
            json_expected_label=args.json_expected_label,
            json_hf_dataset=args.json_hf_dataset,
            json_hf_config=args.json_hf_config,
            json_hf_split=args.json_hf_split,
            json_image_field=args.json_image_field,
            json_no_streaming=args.json_no_streaming,
        )

        if results is None:
            print("Failed to process input")
            return

        # Save results
        os.makedirs('../Risultati/results', exist_ok=True)
        output_json = 'results/misclassified_files_dataset.json' if args.dataset else 'results/misclassified_files_json.json'

        if args.dataset:
            results['dataset_name'] = args.dataset
            results['split'] = args.split
            results['filter_label'] = args.filter_label
        else:
            results['input_json'] = args.input_json
            results['expected_label'] = args.json_expected_label
            results['json_hf_dataset'] = args.json_hf_dataset
            results['json_hf_config'] = args.json_hf_config
            results['json_hf_split'] = args.json_hf_split
            results['json_image_field'] = args.json_image_field
            results['json_no_streaming'] = args.json_no_streaming

        with open(output_json, 'w') as f:
            json.dump(results, f, indent=2)

        print("\n" + "="*60)
        if args.dataset:
            print(f"Results for dataset {args.dataset} (split: {args.split}):")
        else:
            print(f"Results for JSON manifest {args.input_json}:")
        print(f"Total images tested: {results['total_tested']}")
        print(f"Correctly classified: {results['correctly_classified']}")
        print(f"Incorrectly classified: {results['misclassified_count']}")
        print(f"Accuracy: {results['accuracy']:.2%}")
        print(f"\nMisclassified files saved to: {output_json}")
        print("="*60)

        if results['errors'] > 0:
            print(f"\nErrors encountered: {results['errors']}")
            for sample_id, error in results['error_details']:
                print(f"  - {sample_id}: {error}")

        return

    # Local directory mode
    test_dir = args.dir

    if not os.path.exists(test_dir):
        print(f"Error: Directory '{test_dir}' does not exist")
        return

    image_files = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

    # Sort for consistent ordering
    image_files.sort()

    # Use subset if specified
    if args.subset is not None and args.subset < len(image_files):
        if args.reverse:
            image_files = image_files[-args.subset:]
            print(f"Testing last {args.subset} images from {test_dir}")
        else:
            image_files = image_files[:args.subset]
            print(f"Testing first {args.subset} images from {test_dir}")
    else:
        print(f"Testing all {len(image_files)} images from {test_dir}")

    # Determine expected label from directory name
    dir_name = os.path.basename(test_dir).upper()
    if 'FAKE' in dir_name or 'AI' in dir_name:
        expected_label = 1
        label_name = "FAKE"
    else:
        expected_label = 0
        label_name = "REAL"

    print(f"Expected label for this directory: {expected_label} ({label_name})")

    correct = 0
    total = 0
    errors = []
    misclassified = []

    print("\nProcessing images...")
    for img_file in tqdm(image_files):
        try:
            img_path = os.path.join(test_dir, img_file)

            img = Image.open(img_path).convert('RGB')

            # BLIP caption (optional)
            caption_list = [""]
            if blip is not None:
                img_tensor = tform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    caption = blip.generate(img_tensor, sample=False, num_beams=3, max_length=60, min_length=5)
                caption_list = list(caption) if isinstance(caption, (list, tuple)) else [str(caption)]

            text = clip.tokenize(caption_list, truncate=True).to(device)

            with torch.no_grad():
                # Preprocess for CLIP
                image = preprocess_image(img_path, preprocess, image_size).unsqueeze(0).to(device)

                # Get features
                image_features = model.encode_image(image)
                text_features = model.encode_text(text)

                # Classify
                emb = torch.cat((image_features, text_features), 1)
                output = linear(emb.float())
                predict = output.argmax(1).item()

                # Check if prediction matches expected label
                if predict == expected_label:
                    correct += 1
                else:
                    misclassified.append(img_file)
                total += 1

        except Exception as e:
            errors.append((img_file, str(e)))
            print(f"\nError processing {img_file}: {e}")

    # Calculate accuracy
    accuracy = correct / total if total > 0 else 0

    # Create output directory if it doesn't exist
    os.makedirs('../Risultati/results', exist_ok=True)

    # Save misclassified files to JSON
    output_json = 'results/misclassified_files.json'
    with open(output_json, 'w') as f:
        json.dump({
            'directory': test_dir,
            'expected_label': expected_label,
            'expected_label_name': label_name,
            'total_tested': total,
            'correctly_classified': correct,
            'misclassified_count': len(misclassified),
            'accuracy': accuracy,
            'misclassified_files': misclassified,
            'errors': len(errors)
        }, f, indent=2)

    print("\n" + "="*50)
    print(f"Results for images in {args.dir}:")
    print(f"Expected label: {expected_label} ({label_name})")
    print(f"Total images tested: {total}")
    print(f"Correctly classified: {correct}")
    print(f"Incorrectly classified: {total - correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"\nMisclassified files saved to: {output_json}")
    print("="*50)

    if errors:
        print(f"\nErrors encountered: {len(errors)}")
        for img_file, error in errors[:10]:  # Show first 10 errors
            print(f"  - {img_file}: {error}")

if __name__ == '__main__':
    main()
