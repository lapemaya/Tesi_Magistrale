import torch
import clip
from PIL import Image
import torch.nn.functional as F
from torch import nn
import os
from tqdm import tqdm
import argparse
import json

# NEW: HF dataset fallback support for JSON manifests
from datasets import load_dataset
import io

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
    """Open local images robustly and return RGB."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def _load_image_any(value) -> Image.Image:
    """Load image representations possibly coming from HF datasets."""
    if value is None:
        raise ValueError("Image value is None")

    if isinstance(value, Image.Image):
        return value

    if isinstance(value, dict):
        b = value.get("bytes")
        p = value.get("path")
        if b:
            return Image.open(io.BytesIO(b))
        if p:
            return _safe_open_image_rgb(p)
        raise ValueError(f"Unsupported image dict format: keys={list(value.keys())}")

    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))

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
    return candidates[0]


def load_json_manifest_records(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload["records"]
    if isinstance(payload, list):
        return payload
    raise ValueError("JSON manifest must be a list or a dict with key 'records'")


def iter_images_from_json_manifest(
    json_path: str,
    *,
    hf_dataset: str = None,
    hf_config: str = None,
    hf_split: str = "train",
    hf_image_field: str = "image",
    hf_no_streaming: bool = False,
    subset: int = None,
    reverse: bool = False,
):
    """Yield (pil_img, identifier) from a JSON manifest.

    Each record can contain:
    - local path: record['image']['path'] or record['path'/'image_path'/'filename'/'file']
    - HF index: record['index']

    If local path is missing/unavailable and hf_dataset is provided, we fetch by index.
    """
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

        # 1) Local path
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

        # 2) HF fallback by index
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

            pil_img = _load_image_any(ex.get(field))

        if pil_img is None:
            continue

        yield pil_img.convert("RGB"), identifier


def preprocess_image(img_path, preprocess, image_size=224):
    img = _safe_open_image_rgb(img_path)
    img = img.resize((image_size, image_size))
    return preprocess(img)


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='Test FAKE image detection accuracy (image only, no BLIP)')
    parser.add_argument('--subset', type=int, default=None,
                        help='Number of images to test (default: all images)')
    parser.add_argument('--dir', type=str, default='archive/test/FAKE',
                        help='Directory containing images to test (default: archive/test/FAKE)')
    parser.add_argument('--reverse', '-r', action='store_true',
                        help='Take last subset images instead of first')

    # NEW: JSON manifest input (overrides --dir)
    parser.add_argument('--input_json', type=str, default=None,
                        help='Path to a JSON manifest (records with indices/paths). If set, images are read from this manifest instead of --dir.')
    parser.add_argument('--json_hf_dataset', type=str, default=None,
                        help='(JSON mode) HF dataset name used as fallback when JSON has no local paths.')
    parser.add_argument('--json_hf_config', type=str, default=None,
                        help='(JSON mode) Optional HF config/subset name.')
    parser.add_argument('--json_hf_split', type=str, default='train',
                        help='(JSON mode) HF split to use for fallback (default: train).')
    parser.add_argument('--json_image_field', type=str, default='image',
                        help='(JSON mode) HF image field name (default: image).')
    parser.add_argument('--json_no_streaming', action='store_true',
                        help='(JSON mode) Use non-streaming HF mode (recommended for random access by index).')

    # NEW: Force expected label (default: 1 because user wants all images to be FAKE)
    parser.add_argument('--expected_label', type=int, default=1, choices=[0, 1],
                        help='Expected label for all tested images (0=REAL, 1=FAKE). Default=1 (FAKE).')

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load CLIP
    print("Loading CLIP model...")
    model, preprocess = clip.load("ViT-B/32", device=device)

    # Load fine-tuned CLIP model
    print("Loading fine-tuned CLIP model...")
    try:
        model = torch.load("../finetune_clip.pt", map_location=device)
        model.eval()
        model = model.to(device)
        print("Fine-tuned CLIP model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load fine-tuned model: {e}")
        print("Using base CLIP model instead")

    # Load linear classifier (for image features only)
    print("Loading linear classifier...")
    linear_model = None
    classifier = None
    use_linear = False
    try:
        linear_model = torch.load('../clip_linear.pt', map_location=device)
        linear_model.eval()
        linear_model = linear_model.to(device)
        print("Linear classifier loaded successfully")

        input_size = linear_model.fc1.in_features
        print(f"Linear classifier expects input size: {input_size}")

        use_linear = True
        classifier = linear_model  # callable nn.Module
        if input_size == 1024:
            print("Warning: Linear classifier expects concatenated features (image+text)")
            print("Will pad image features with zeros for text features")

    except Exception as e:
        print(f"Warning: Could not load linear classifier: {e}")
        print("Will use CLIP's zero-shot classification instead")
        linear_model = None
        classifier = None
        use_linear = False

    correct = 0
    total = 0
    errors = []
    misclassified = []

    expected_label = int(args.expected_label)
    label_name = "FAKE" if expected_label == 1 else "REAL"

    if args.input_json is not None:
        print(f"\nInput mode: JSON manifest -> {args.input_json}")
        print(f"Expected label for ALL inputs: {expected_label} ({label_name})")
        iterator = iter_images_from_json_manifest(
            args.input_json,
            hf_dataset=args.json_hf_dataset,
            hf_config=args.json_hf_config,
            hf_split=args.json_hf_split,
            hf_image_field=args.json_image_field,
            hf_no_streaming=args.json_no_streaming,
            subset=args.subset,
            reverse=args.reverse,
        )
        if args.subset is not None:
            total_planned = args.subset
        else:
            try:
                total_planned = len(load_json_manifest_records(args.input_json))
            except Exception:
                total_planned = None
    else:
        # Get all images from folder
        test_dir = args.dir
        image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'))]
        image_files.sort()

        if args.subset is not None and args.subset < len(image_files):
            if args.reverse:
                image_files = image_files[-args.subset:]
                print(f"Testing last {args.subset} images from {test_dir}")
            else:
                image_files = image_files[:args.subset]
                print(f"Testing first {args.subset} images from {test_dir}")
        else:
            print(f"Testing all {len(image_files)} images from {test_dir}")

        print(f"\nExpected label for ALL inputs: {expected_label} ({label_name})")

        def _folder_iter():
            for img_file in image_files:
                yield os.path.join(test_dir, img_file), img_file

        iterator = _folder_iter()
        total_planned = len(image_files)

    print("\nProcessing images...")
    pbar = tqdm(total=total_planned, desc="Images")

    for item in iterator:
        try:
            if args.input_json is not None:
                img, identifier = item
                image = preprocess(img).unsqueeze(0).to(device)
            else:
                img_path, img_file = item
                identifier = img_file
                image = preprocess_image(img_path, preprocess, image_size=224).unsqueeze(0).to(device)

            with torch.no_grad():
                if use_linear and classifier is not None and callable(classifier):
                    image_features = model.encode_image(image)

                    if getattr(linear_model, 'fc1', None) is not None and linear_model.fc1.in_features == 1024:
                        text_features_dummy = torch.zeros(1, 512).to(device)
                        emb = torch.cat((image_features, text_features_dummy), 1)
                    else:
                        emb = image_features

                    output = classifier(emb.float())
                    predict = output.argmax(1).item()
                else:
                    image_features = model.encode_image(image)

                    text_prompts = ["a real photo", "an AI generated image"]
                    text = clip.tokenize(text_prompts).to(device)
                    text_features = model.encode_text(text)

                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                    similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                    predict = similarity.argmax().item()

                if predict == expected_label:
                    correct += 1
                else:
                    misclassified.append(identifier)
                total += 1
                pbar.update(1)

        except Exception as e:
            errors.append((str(item), str(e)))
            print(f"\nError processing {item}: {e}")
            if total_planned is None:
                pbar.update(1)
            else:
                pbar.update(1)

    pbar.close()

    accuracy = correct / total if total > 0 else 0

    os.makedirs('../Risultati/results', exist_ok=True)

    output_json = 'results/misclassified_files_image_only.json'
    with open(output_json, 'w') as f:
        json.dump({
            'input_mode': 'json' if args.input_json else 'folder',
            'directory': None if args.input_json else args.dir,
            'input_json': args.input_json,
            'json_hf_dataset': args.json_hf_dataset,
            'json_hf_config': args.json_hf_config,
            'json_hf_split': args.json_hf_split,
            'json_image_field': args.json_image_field,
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
    if args.input_json:
        print(f"Results for images in JSON manifest {args.input_json}:")
    else:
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
        for img_file, error in errors[:10]:
            print(f"  - {img_file}: {error}")
