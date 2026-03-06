import torch
import clip
from PIL import Image
import torch.nn.functional as F
from torch import nn
from torchvision import transforms
import os
import sys
from tqdm import tqdm
# from blipmodels import blip_decoder
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
import io
import traceback

# Add parent directory to path for blipmodels import
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

# NEW: make BLIP optional (repo may have an empty/truncated blipmodels/vit.py)
try:
    from blipmodels import blip_decoder  # type: ignore
except Exception as _blip_import_err:
    blip_decoder = None  # type: ignore
    _BLIP_IMPORT_ERROR = _blip_import_err
else:
    _BLIP_IMPORT_ERROR = None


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


def _clip_normalize(img_0_1: torch.Tensor) -> torch.Tensor:
    """Normalize [0,1] RGB tensor (B,3,H,W) with CLIP mean/std."""
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img_0_1.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img_0_1.device).view(1, 3, 1, 1)
    return (img_0_1 - mean) / std


def fgsm_attack_pixel_space(img_0_1: torch.Tensor, epsilon: float, grad: torch.Tensor) -> torch.Tensor:
    """FGSM in pixel space: adv = clamp(img + eps*sign(grad), 0, 1)."""
    adv = img_0_1 + epsilon * grad.sign()
    return adv.clamp(0.0, 1.0)


def _perturbation_linf(delta: torch.Tensor) -> float:
    return float(delta.abs().max().item())


def fgsm_attack(image_tensor, epsilon, data_grad):
    """Deprecated helper (kept for backward compatibility).

    NOTE: For CLIP this is *not* the right space to attack, because `image_tensor`
    is typically already normalized. Use `fgsm_attack_pixel_space` instead.
    """
    sign_data_grad = data_grad.sign()
    perturbed_image = image_tensor + epsilon * sign_data_grad
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image


def _clip_preprocess_pixel_0_1(pil_img: Image.Image, device: str) -> torch.Tensor:
    """Return a (1,3,224,224) float tensor in [0,1] matching CLIP's size."""
    clip_size = 224
    if hasattr(Image, 'Resampling'):
        resample = Image.Resampling.BICUBIC
    else:
        nearest = getattr(Image, 'NEAREST', 0)
        resample = getattr(Image, 'BICUBIC', nearest)
    img_resized = pil_img.resize((clip_size, clip_size), resample=resample)
    return transforms.ToTensor()(img_resized).unsqueeze(0).to(device)


def _load_image_any(value) -> Image.Image:
    """Load an image from different HF datasets representations.

    Handles:
    - PIL.Image.Image
    - dict with keys {"path", "bytes"} (datasets.Image)
    - raw bytes / bytearray
    """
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
            return Image.open(p)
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


def load_json_manifest_records(
    json_path: str,
    max_samples: int = None,
    reverse: bool = False,
):
    """Load JSON manifest records.

    Expected formats:
    - {"records": [ ... ]}
    - [ ... ]

    Each record may contain:
    - index: int (HF sample index)
    - label: int (optional)
    - image.path or path/image_path/filename/file (optional)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        records = payload["records"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("JSON manifest must be either a list or a dict with key 'records'")

    if reverse:
        records = list(reversed(records))

    if max_samples is not None:
        records = records[:max_samples]

    return records


def _iter_examples_from_json_manifest(
    json_path: str,
    hf_dataset: str,
    split: str,
    image_field: str = "image",
    hf_config: str = None,
    use_streaming: bool = True,
    max_samples: int = None,
    reverse: bool = False,
):
    """Yield examples from a JSON manifest.

    Strategy:
    1) If record contains a local path, load it.
    2) Else if record contains an index, fetch the sample from HF dataset.

    Yields dicts with at least: {"image": PIL.Image, "label": int, "id": str}
    """
    records = load_json_manifest_records(json_path, max_samples=max_samples, reverse=reverse)

    hf_ds = None
    if hf_dataset is not None:
        hf_ds = load_dataset(hf_dataset, hf_config, split=split, streaming=use_streaming)

    base_dir = os.path.dirname(os.path.abspath(json_path))

    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue

        # Try local path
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
            img_path_abs = img_path if os.path.isabs(img_path) else os.path.join(base_dir, img_path)
            if os.path.exists(img_path_abs):
                pil_img = Image.open(img_path_abs)
            elif os.path.exists(img_path):
                pil_img = Image.open(img_path)

        # HF fallback
        if pil_img is None and hf_ds is not None and rec.get("index") is not None:
            idx = int(rec["index"])
            if use_streaming:
                ex = None
                for j, e in enumerate(hf_ds):
                    if j == idx:
                        ex = e
                        break
                if ex is None:
                    continue
            else:
                ex = hf_ds[idx]

            field = image_field
            if field not in ex or ex.get(field) is None:
                field = _pick_first_existing_field(ex, [image_field, "png", "jpg", "image", "img"])

            v = ex.get(field)
            pil_img = _load_image_any(v)

            # Prefer label from HF if present
            if "label" not in rec and isinstance(ex, dict) and "label" in ex:
                rec = dict(rec)
                rec["label"] = ex.get("label")

        if pil_img is None:
            continue

        pil_img = pil_img.convert("RGB")

        # Extract prompt if available (for fallback when BLIP is not available)
        prompt = None
        if "extra" in rec and isinstance(rec["extra"], dict):
            if "json" in rec["extra"] and isinstance(rec["extra"]["json"], dict):
                prompt = rec["extra"]["json"].get("prompt")
        if prompt is None:
            prompt = rec.get("prompt")  # fallback: direct field

        yield {
            "image": pil_img,
            "label": rec.get("label", None),
            "id": str(rec.get("id", rec.get("index", i))),
            "prompt": prompt,
        }


def test_with_fgsm(
    model,
    linear,
    blip,
    preprocess,
    tform,
    device,
    dataset_name,
    split,
    epsilon,
    max_samples=None,
    filter_label=None,
    use_streaming=True,
    use_blip: bool = True,
    # NEW: JSON manifest mode
    input_json: str = None,
    json_hf_config: str = None,
    json_image_field: str = "image",
    json_reverse: bool = False,
    # NEW: force label for all samples (useful when your input set is all-fake)
    force_label: int = None,
):
    """
    Test model accuracy under FGSM attack.

    Args:
        model: CLIP model
        linear: linear classifier
        blip: BLIP model for captioning
        preprocess: CLIP preprocessing function
        tform: BLIP transform
        device: torch device
        dataset_name: HuggingFace dataset name
        split: dataset split
        epsilon: FGSM perturbation strength
        max_samples: maximum number of samples to test
        filter_label: filter by label (0=REAL, 1=FAKE)
        use_streaming: if True, use streaming mode; if False, download dataset

    Returns:
        accuracy: classification accuracy
        total: total samples tested
    """
    print(f"\nTesting with epsilon={epsilon:.4f}...")

    # Load dataset
    try:
        if input_json is not None:
            dataset = _iter_examples_from_json_manifest(
                input_json,
                hf_dataset=dataset_name,
                hf_config=json_hf_config,
                split=split,
                image_field=json_image_field,
                use_streaming=use_streaming,
                max_samples=max_samples,
                reverse=json_reverse,
            )
            dataset_is_generator = True
        else:
            dataset_is_generator = False
            if use_streaming:
                dataset = load_dataset(dataset_name, split=split, streaming=True)
            else:
                dataset = load_dataset(dataset_name, split=split)

                # Filter by label if specified
                if filter_label is not None:
                    dataset = dataset.filter(lambda x: x.get('label', None) == filter_label)

                # Limit samples if specified
                if max_samples is not None and len(dataset) > max_samples:
                    dataset = dataset.select(range(max_samples))

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return 0.0, 0

    correct = 0
    total = 0

    # Set up progress bar based on mode
    if dataset_is_generator or use_streaming:
        pbar = tqdm(desc=f"ε={epsilon:.4f}", total=max_samples)
    else:
        pbar = tqdm(desc=f"ε={epsilon:.4f}", total=len(dataset))

    for idx, example in enumerate(dataset):
        # For streaming/generator mode, check if we've processed enough samples
        if (dataset_is_generator or use_streaming) and max_samples is not None and total >= max_samples:
            break

        try:
            # JSON manifest yields already normalized examples
            if input_json is not None:
                img = example.get("image")
                json_prompt = example.get("prompt")  # extract prompt from JSON
                # If user forces a label, use it. Otherwise: example label -> filter_label -> default 1 (FAKE)
                if force_label is not None:
                    true_label = int(force_label)
                else:
                    ex_lab = example.get("label", None)
                    if ex_lab is not None:
                        true_label = int(ex_lab)
                    elif filter_label is not None:
                        true_label = int(filter_label)
                    else:
                        true_label = 1
            else:
                # For streaming mode, filter by label if specified
                if use_streaming and filter_label is not None and 'label' in example:
                    if example['label'] != filter_label:
                        continue

                # Get image
                if 'image' in example:
                    img = example['image']
                elif 'img' in example:
                    img = example['img']
                else:
                    img = None
                    for key, value in example.items():
                        if isinstance(value, Image.Image):
                            img = value
                            break
                    if img is None:
                        continue

                # Convert to RGB
                if not isinstance(img, Image.Image):
                    img = Image.open(io.BytesIO(img))
                img = img.convert('RGB')

                # Get true label
                true_label = example.get('label', filter_label if filter_label is not None else 1)
                json_prompt = None  # no JSON prompt in standard HF mode

            # Process with BLIP (caption generation)
            caption_str = ""
            if use_blip and blip is not None:
                img_tensor_blip = tform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    caption = blip.generate(
                        img_tensor_blip,
                        sample=False,
                        num_beams=3,
                        max_length=60,
                        min_length=5
                    )
                caption_str = caption[0] if isinstance(caption, (list, tuple)) and len(caption) > 0 else str(caption)
            else:
                # BLIP not available: use prompt from JSON if available
                if input_json is not None and json_prompt:
                    caption_str = json_prompt
                else:
                    caption_str = ""  # empty text

            # Tokenize caption for CLIP (context length fixed at 77)
            text = clip.tokenize([caption_str], truncate=True).to(device)

            # --- CLIP preprocessing (pixel space, fixed size 224x224) ---
            img_0_1 = _clip_preprocess_pixel_0_1(img, device)
            img_0_1.requires_grad = True
            img_norm = _clip_normalize(img_0_1)

            if epsilon > 0:
                # Get image features with gradient (w.r.t. pixel-space tensor)
                image_features = model.encode_image(img_norm)

                # Get text features (no gradient needed)
                with torch.no_grad():
                    text_features = model.encode_text(text)

                # Combine features and classify
                emb = torch.cat((image_features, text_features), 1)
                output = linear(emb.float())

                # Loss
                loss = F.cross_entropy(output, torch.tensor([true_label]).to(device))

                # Zero gradients
                model.zero_grad(set_to_none=True)
                linear.zero_grad(set_to_none=True)
                if img_0_1.grad is not None:
                    img_0_1.grad.zero_()

                # Backprop
                loss.backward()

                # Apply FGSM in pixel space
                data_grad = img_0_1.grad.detach()
                adv_0_1 = fgsm_attack_pixel_space(img_0_1.detach(), float(epsilon), data_grad)
                adv_norm = _clip_normalize(adv_0_1)

                # Re-classify with perturbed image
                with torch.no_grad():
                    image_features_adv = model.encode_image(adv_norm)
                    emb_adv = torch.cat((image_features_adv, text_features), 1)
                    output_adv = linear(emb_adv.float())
                    predict = output_adv.argmax(1).item()

            else:
                # No attack (baseline)
                with torch.no_grad():
                    image_features = model.encode_image(img_norm)
                    text_features = model.encode_text(text)
                    emb = torch.cat((image_features, text_features), 1)
                    output = linear(emb.float())
                    predict = output.argmax(1).item()

            # Check prediction
            if predict == true_label:
                correct += 1
            total += 1
            pbar.update(1)

        except Exception as e:
            print(f"\nError processing sample {idx}: {e}")
            traceback.print_exc(limit=3)
            continue

    pbar.close()

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, total


def plot_results(epsilons, accuracies, output_path='results/fgsm_accuracy_plot.png'):
    """
    Plot accuracy vs epsilon.

    Args:
        epsilons: list of epsilon values
        accuracies: list of accuracy values
        output_path: path to save plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(epsilons, accuracies, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Epsilon (Perturbation Strength)', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Accuracy under FGSM Attack', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])

    # Add value labels on points
    for eps, acc in zip(epsilons, accuracies):
        plt.annotate(f'{acc:.3f}',
                    xy=(eps, acc),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Test model accuracy under iterative FGSM attack')
    parser.add_argument('--dataset', type=str, default='Hemg/AI-Generated-vs-Real-Images-Datasets',
                        help='HuggingFace dataset name')
    parser.add_argument('--split', type=str, default='train',
                        help='Dataset split to use (default: train)')
    parser.add_argument('--filter_label', type=int, default=None, choices=[0, 1],
                        help='Filter images by label: 0 for REAL, 1 for FAKE/AI-Generated')
    parser.add_argument('--max_samples', type=int, default=100,
                        help='Maximum number of samples to test per epsilon (default: 100)')
    parser.add_argument('--epsilon_start', type=float, default=0.0,
                        help='Starting epsilon value (default: 0.0)')
    parser.add_argument('--epsilon_end', type=float, default=0.3,
                        help='Ending epsilon value (default: 0.3)')
    parser.add_argument('--epsilon_steps', type=int, default=10,
                        help='Number of epsilon steps (default: 10)')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results (default: results)')
    parser.add_argument('--no_streaming', action='store_true',
                        help='Download dataset instead of using streaming mode')
    parser.add_argument('--no_blip', action='store_true',
                        help='Disable BLIP captioning (uses empty text) to avoid downloads and isolate CLIP-side issues')

    # NEW: JSON manifest mode
    parser.add_argument('--input_json', type=str, default=None,
                        help='Path to a JSON manifest (records with indices/paths). If set, samples are taken from this manifest instead of iterating the HF dataset directly.')
    parser.add_argument('--json_hf_config', type=str, default=None,
                        help='Optional HF config/subset name used with --input_json (passed to load_dataset).')
    parser.add_argument('--json_image_field', type=str, default='image',
                        help='HF image field to use in JSON fallback mode (default: image).')
    parser.add_argument('--json_reverse', action='store_true',
                        help='When using --input_json, iterate records from last to first.')

    # NEW: Force all labels (works for both dataset + JSON mode)
    parser.add_argument('--force_label', type=int, default=None, choices=[0, 1],
                        help='Force the ground-truth label for every sample (0=REAL, 1=FAKE). Useful when your inputs are all fake.')

    args = parser.parse_args()

    # If force_label is set, it overrides filter_label (filtering becomes meaningless)
    if args.force_label is not None:
        print(f"Forcing all sample labels to: {args.force_label}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load CLIP model
    print("\nLoading CLIP model...")
    model, preprocess = clip.load("ViT-B/32", device=device)

    # Load fine-tuned CLIP (optional)
    finetune_path = "finetune_clip.pt"
    if os.path.exists(finetune_path) and os.path.getsize(finetune_path) > 0:
        print("Loading fine-tuned CLIP model...")
        model = torch.load(finetune_path, map_location=device)
        model.eval()
        model = model.to(device)
    else:
        print(f"Warning: '{finetune_path}' is missing or empty. Using base CLIP model instead.")

    # Load linear classifier
    linear_path = 'clip_linear.pt'
    if not (os.path.exists(linear_path) and os.path.getsize(linear_path) > 0):
        raise FileNotFoundError(
            f"Linear classifier checkpoint '{linear_path}' is missing or empty. "
            "You need a trained classifier to run this script."
        )

    print("Loading linear classifier...")
    linear = torch.load(linear_path, map_location=device)
    linear.eval()
    linear = linear.to(device)

    # Load BLIP model (optional)
    blip = None
    if not args.no_blip:
        if blip_decoder is None:
            print("BLIP requested but could not be imported. Falling back to --no_blip.")
            print(f"BLIP import error: {_BLIP_IMPORT_ERROR}")
            print("Tip: your file 'De-Fake/blipmodels/vit.py' appears to be empty (0 bytes).")
            args.no_blip = True
        else:
            print("Loading BLIP model...")
            blip = blip_decoder(
                pretrained='https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_capfilt_large.pth',
                image_size=224,
                vit='base'
            )
            blip.eval()
            blip = blip.to(device)

    if args.no_blip:
        print("BLIP disabled (--no_blip). Using empty captions.")

    # Transform for BLIP
    tform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    # Generate epsilon values
    epsilons = np.linspace(args.epsilon_start, args.epsilon_end, args.epsilon_steps)

    print("\n" + "="*70)
    print(f"Testing Configuration:")
    print(f"Dataset: {args.dataset}")
    print(f"Split: {args.split}")
    print(f"Streaming mode: {not args.no_streaming}")
    print(f"Filter label: {args.filter_label if args.filter_label is not None else 'None (all labels)'}")
    print(f"Samples per epsilon: {args.max_samples}")
    print(f"Epsilon range: [{args.epsilon_start}, {args.epsilon_end}]")
    print(f"Epsilon steps: {args.epsilon_steps}")
    print("="*70)

    # Test for each epsilon value
    results = {
        'epsilons': epsilons.tolist(),
        'accuracies': [],
        'total_samples': [],
        'dataset': args.dataset,
        'split': args.split,
        'filter_label': args.filter_label,
        'max_samples': args.max_samples,
        'streaming_mode': not args.no_streaming
    }

    for epsilon in epsilons:
        accuracy, total = test_with_fgsm(
            model, linear, blip, preprocess, tform, device,
            args.dataset, args.split, epsilon,
            max_samples=args.max_samples,
            filter_label=args.filter_label,
            use_streaming=not args.no_streaming,
            use_blip=not args.no_blip,
            input_json=args.input_json,
            json_hf_config=args.json_hf_config,
            json_image_field=args.json_image_field,
            json_reverse=args.json_reverse,
            force_label=args.force_label,
        )

        results['accuracies'].append(accuracy)
        results['total_samples'].append(total)

        print(f"Epsilon: {epsilon:.4f} - Accuracy: {accuracy:.4f} ({total} samples)")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save results to JSON
    output_json = os.path.join(args.output_dir, 'fgsm_results.json')
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_json}")

    # Plot results
    plot_results(results['epsilons'], results['accuracies'],
                output_path=os.path.join(args.output_dir, 'fgsm_accuracy_plot.png'))

    # Print summary
    print("\n" + "="*70)
    print("FGSM Attack Results Summary:")
    print("="*70)
    print(f"{'Epsilon':<15} {'Accuracy':<15} {'Samples':<15}")
    print("-"*70)
    for eps, acc, total in zip(results['epsilons'], results['accuracies'], results['total_samples']):
        print(f"{eps:<15.4f} {acc:<15.4f} {total:<15}")
    print("="*70)

    # Calculate accuracy drop
    baseline_acc = results['accuracies'][0]
    final_acc = results['accuracies'][-1]
    acc_drop = baseline_acc - final_acc
    acc_drop_pct = (acc_drop / baseline_acc * 100) if baseline_acc > 0 else 0

    print(f"\nBaseline Accuracy (ε=0): {baseline_acc:.4f}")
    print(f"Final Accuracy (ε={args.epsilon_end}): {final_acc:.4f}")
    print(f"Accuracy Drop: {acc_drop:.4f} ({acc_drop_pct:.2f}%)")
    print("="*70)


if __name__ == '__main__':
    main()
