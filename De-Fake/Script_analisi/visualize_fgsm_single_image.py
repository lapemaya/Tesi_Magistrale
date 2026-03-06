import os
import io
import sys
import argparse
import json

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch import nn

import clip
from PIL import Image
from torchvision import transforms

from datasets import load_dataset
# from blipmodels import blip_decoder

# Add parent directory to path for blipmodels import
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

# NEW: make BLIP optional (repo may have empty/truncated blipmodels/vit.py)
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


def fgsm_attack(image_tensor, epsilon, data_grad):
    """
    Fast Gradient Sign Method (FGSM) attack.

    Args:
        image_tensor: input image tensor
        epsilon: perturbation strength
        data_grad: gradient of loss w.r.t. input

    Returns:
        perturbed_image: adversarial example
    """
    # Collect the element-wise sign of the data gradient
    sign_data_grad = data_grad.sign()

    # Create the perturbed image by adjusting each pixel of the input image
    perturbed_image = image_tensor + epsilon * sign_data_grad

    # Adding clipping to maintain [0,1] range
    perturbed_image = torch.clamp(perturbed_image, 0, 1)

    return perturbed_image


def compute_fft_spectrum(image_array):
    """
    Compute 2D FFT spectrum of an RGB image.

    Args:
        image_array: RGB image numpy array [H, W, 3]

    Returns:
        magnitude_spectrum: FFT magnitude spectrum [H, W, 3]
    """
    spectrums = []

    for channel in range(3):
        # Apply 2D FFT
        f_transform = np.fft.fft2(image_array[:, :, channel])
        f_transform_shifted = np.fft.fftshift(f_transform)

        # Get magnitude spectrum
        magnitude = np.abs(f_transform_shifted)

        # Log scale for better visualization
        magnitude_log = np.log(magnitude + 1e-10)

        spectrums.append(magnitude_log)

    # Stack channels
    magnitude_spectrum = np.stack(spectrums, axis=2)

    return magnitude_spectrum


def tensor_to_image(tensor):
    """
    Convert a CLIP-preprocessed tensor back to displayable image.

    Args:
        tensor: image tensor [C, H, W] (normalized)

    Returns:
        image_array: numpy array [H, W, C] in [0, 1] range
    """
    # CLIP uses ImageNet normalization
    mean = np.array([0.48145466, 0.4578275, 0.40821073])
    std = np.array([0.26862954, 0.26130258, 0.27577711])

    # Denormalize
    img = tensor.cpu().detach().numpy()
    img = img.transpose(1, 2, 0)  # [C, H, W] -> [H, W, C]
    img = img * std + mean
    img = np.clip(img, 0, 1)

    return img


def load_image_from_dataset(dataset_name, split, index=0, filter_label=None):
    """
    Load an image from a Hugging Face dataset.

    Args:
        dataset_name: name of the HuggingFace dataset
        split: dataset split (train, test, validation)
        index: index of the image to load
        filter_label: filter by label (0=REAL, 1=FAKE) before indexing

    Returns:
        img: PIL Image
        true_label: label of the image (if available)
    """
    print(f"Loading image from dataset: {dataset_name} (split: {split}, index: {index})")

    try:
        dataset = load_dataset(dataset_name, split=split)
        print(f"Dataset loaded: {len(dataset)} samples")

        first_sample = dataset[0] if len(dataset) > 0 else None
        if first_sample is not None:
            print(f"Dataset keys: {list(first_sample.keys())}")
            if 'label' in first_sample:
                print(f"Sample label: {first_sample['label']} (type: {type(first_sample['label'])})")
            for key in ['label', 'labels', 'class', 'category', 'target']:
                if key in first_sample:
                    print(f"Found label field: '{key}'")
                    break

        # Filter by label if specified
        if filter_label is not None:
            original_len = len(dataset)

            # Try to find the correct label field
            label_field = None
            if len(dataset) > 0:
                first_sample = dataset[0]
                for key in ['label', 'labels', 'class', 'category', 'target']:
                    if key in first_sample:
                        label_field = key
                        break

            if label_field is None:
                available = list(first_sample.keys()) if first_sample is not None else 'N/A'
                print(f"Warning: No label field found in dataset. Available fields: {available}")
                print("Skipping label filtering.")
            else:
                # Filter with more robust comparison
                def label_matches(x):
                    val = x.get(label_field, None)
                    if val is None:
                        return False
                    # Handle different types
                    if isinstance(val, (int, bool)):
                        return int(val) == filter_label
                    elif isinstance(val, str):
                        # Try to match string labels
                        if filter_label == 0:
                            return val.lower() in ['real', 'true', '0', 'human']
                        elif filter_label == 1:
                            return val.lower() in ['fake', 'false', '1', 'ai', 'generated', 'synthetic']
                    return False

                dataset = dataset.filter(label_matches)
                print(f"Filtered to label {filter_label}: {len(dataset)} samples (from {original_len})")

                if len(dataset) == 0:
                    print(f"\nWarning: Filtering resulted in 0 samples!")
                    print(f"This might mean the dataset uses different label values.")
                    print(f"Try running without --filter_label to see all available samples.")
                    raise ValueError(f"No samples found with label {filter_label}")

        if index >= len(dataset):
            raise ValueError(f"Index {index} out of range. Dataset has {len(dataset)} samples.")

        # Get the example
        example = dataset[index]

        # Extract image
        if 'image' in example:
            img = example['image']
        elif 'img' in example:
            img = example['img']
        else:
            # Try to find any PIL Image in the example
            img = None
            for key, value in example.items():
                if isinstance(value, Image.Image):
                    img = value
                    break
            if img is None:
                raise ValueError("No image found in dataset example")

        # Convert to PIL Image if needed
        if not isinstance(img, Image.Image):
            # Some datasets store bytes; others store dicts. Handle bytes-like only.
            if isinstance(img, (bytes, bytearray, memoryview)):
                img = Image.open(io.BytesIO(img))
            else:
                raise ValueError(f"Unsupported non-PIL image type: {type(img)}")

        img = img.convert('RGB')

        # Get label if available (try multiple field names)
        true_label = None
        for label_field in ['label', 'labels', 'class', 'category', 'target']:
            if label_field in example:
                val = example[label_field]
                # Convert to 0/1 if needed
                if isinstance(val, bool):
                    true_label = int(val)
                elif isinstance(val, int):
                    true_label = val
                elif isinstance(val, str):
                    # Try to map string labels to 0/1
                    if val.lower() in ['real', 'true', '0', 'human']:
                        true_label = 0
                    elif val.lower() in ['fake', 'false', '1', 'ai', 'generated', 'synthetic']:
                        true_label = 1
                break

        print(f"Image loaded successfully. Label: {true_label}")

        return img, true_label

    except Exception as e:
        print(f"Error loading image from dataset: {e}")
        raise


def _clip_normalize(img_0_1: torch.Tensor) -> torch.Tensor:
    """Normalize [0,1] RGB tensor (B,3,H,W) with CLIP mean/std."""
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img_0_1.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img_0_1.device).view(1, 3, 1, 1)
    return (img_0_1 - mean) / std


def _to_tensor_0_1(pil_img: Image.Image) -> torch.Tensor:
    """Convert PIL to float tensor in [0,1], shape (1,3,H,W)."""
    return transforms.ToTensor()(pil_img).unsqueeze(0)


def fgsm_attack_pixel_space(
    img_0_1: torch.Tensor,
    epsilon: float,
    grad: torch.Tensor,
    clamp_min: float = 0.0,
    clamp_max: float = 1.0,
) -> torch.Tensor:
    """FGSM in pixel space.

    We perturb the *pixel* tensor in [0,1]. This is the usual definition of FGSM.
    """
    adv = img_0_1 + epsilon * grad.sign()
    return adv.clamp(clamp_min, clamp_max)


def _perturbation_stats(delta: torch.Tensor) -> dict:
    """Compute useful stats for a perturbation delta in pixel space."""
    # delta: (1,3,H,W)
    l_inf = delta.abs().max().item()
    l2 = torch.linalg.vector_norm(delta.reshape(-1), ord=2).item()
    l1 = torch.linalg.vector_norm(delta.reshape(-1), ord=1).item()
    mean_abs = delta.abs().mean().item()
    return {"l_inf": l_inf, "l2": l2, "l1": l1, "mean_abs": mean_abs}


def load_image_from_json_manifest(
    json_path: str,
    *,
    index_in_json: int = 0,
    hf_dataset: str = None,
    hf_config: str = None,
    hf_split: str = "train",
    hf_image_field: str = "image",
    hf_no_streaming: bool = False,
):
    """Load a single image from a JSON manifest.

    The JSON can be:
    - {"records": [...]} or a raw list

    Each record can contain:
    - local path: record['image']['path'] or record['path'/'image_path'/'filename'/'file']
    - HF index: record['index']

    Returns:
        pil_img, label_or_None, identifier
    """
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        records = payload["records"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("JSON manifest must be a list or a dict with key 'records'")

    if not records:
        raise ValueError("JSON manifest is empty")

    if index_in_json < 0 or index_in_json >= len(records):
        raise ValueError(f"index_in_json {index_in_json} out of range (0..{len(records)-1})")

    rec = records[index_in_json]
    if not isinstance(rec, dict):
        raise ValueError(f"JSON record at {index_in_json} is not an object")

    base_dir = os.path.dirname(os.path.abspath(json_path))
    identifier = str(rec.get("id", rec.get("index", index_in_json)))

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
            pil_img = Image.open(p_abs)
        elif os.path.exists(img_path):
            pil_img = Image.open(img_path)

    # 2) HF fallback
    label = rec.get("label", None)
    if pil_img is None and hf_dataset is not None and rec.get("index") is not None:
        hf_ds = load_dataset(
            hf_dataset,
            hf_config,
            split=hf_split,
            streaming=not hf_no_streaming,
        )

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
                raise ValueError(f"HF streaming fallback couldn't reach index={idx}")

        field = hf_image_field
        if field not in ex or ex.get(field) is None:
            field = _pick_first_existing_field(ex, [hf_image_field, "png", "jpg", "image", "img"])

        pil_img = _load_image_any(ex.get(field))
        if label is None:
            label = ex.get("label", None)

    if pil_img is None:
        raise ValueError("Could not load image from JSON record (no valid path, and/or HF fallback not configured)")

    # Extract prompt if available (for fallback when BLIP is not available)
    prompt = None
    if "extra" in rec and isinstance(rec["extra"], dict):
        if "json" in rec["extra"] and isinstance(rec["extra"]["json"], dict):
            prompt = rec["extra"]["json"].get("prompt")
    if prompt is None:
        prompt = rec.get("prompt")  # fallback: direct field

    return pil_img.convert("RGB"), label, identifier, prompt


def _load_image_any(value) -> Image.Image:
    """Load an image from different HF datasets representations.

    Supports:
    - PIL.Image.Image
    - dict with keys {"path","bytes"}
    - bytes/bytearray/memoryview
    - str path
    """
    if value is None:
        raise ValueError("Image value is None")

    if isinstance(value, Image.Image):
        return value

    if isinstance(value, str):
        return Image.open(value)

    if isinstance(value, dict):
        b = value.get("bytes")
        p = value.get("path")
        if b is not None:
            return Image.open(io.BytesIO(b))
        if p is not None:
            return Image.open(p)
        # Some datasets store raw data under different keys
        for _, v in value.items():
            if isinstance(v, (bytes, bytearray, memoryview)):
                return Image.open(io.BytesIO(bytes(v)))
        raise ValueError(f"Unsupported image dict format: keys={list(value.keys())}")

    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(value)))

    # Numpy / torch tensors etc.
    if hasattr(value, "tobytes"):
        try:
            return Image.open(io.BytesIO(value.tobytes()))
        except Exception:
            pass

    raise ValueError(f"Unsupported image value type: {type(value)}")


def _pick_first_existing_field(example: dict, candidates: list) -> str:
    """Pick first available non-null field from example."""
    for field in candidates:
        if field in example and example[field] is not None:
            return field
    return candidates[0] if candidates else "image"


def attack_single_image(image_input, model, linear, blip, preprocess, tform, device,
                       epsilons, true_label=1, json_prompt=None):
    """
    Apply FGSM attack on a single image with multiple epsilon values.

    Args:
        image_input: path to image (str) or PIL Image
        model: CLIP model
        linear: linear classifier
        blip: BLIP model
        preprocess: CLIP preprocessing
        tform: BLIP transform
        device: torch device
        epsilons: list of epsilon values
        true_label: ground truth label (0=REAL, 1=FAKE)

    Returns:
        results: dict with original and perturbed images, predictions, FFT spectrums
    """
    # Load image if path provided, otherwise use PIL Image directly
    if isinstance(image_input, str):
        print(f"Loading image from file: {image_input}")
        img = Image.open(image_input).convert('RGB')
    elif isinstance(image_input, Image.Image):
        print(f"Using provided PIL Image")
        img = image_input.convert('RGB')
    else:
        raise ValueError("image_input must be either a file path (str) or PIL Image")

    # Generate caption with BLIP
    caption_str = ""
    if blip is not None:
        print("Generating caption with BLIP...")
        img_tensor_blip = tform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            caption = blip.generate(img_tensor_blip, sample=False, num_beams=3,
                                  max_length=60, min_length=5)
        caption_str = caption[0] if isinstance(caption, (list, tuple)) and len(caption) > 0 else str(caption)
        print(f"Caption: {caption_str}")
    else:
        # BLIP not available: use prompt from JSON if available
        if json_prompt:
            caption_str = json_prompt
            print(f"BLIP disabled/unavailable. Using prompt from JSON: {caption_str}")
        else:
            caption_str = ""
            print("BLIP disabled/unavailable. Using empty caption.")

    # Tokenize caption (this stays fixed)
    text = clip.tokenize([caption_str], truncate=True).to(device)

    # --- IMPORTANT: work in pixel space for FGSM ---
    # Get pixel tensor in [0,1] at 224x224 (match CLIP expected size)
    clip_size = 224
    if hasattr(Image, 'Resampling'):
        resample = Image.Resampling.BICUBIC
    else:
        nearest = getattr(Image, 'NEAREST', 0)
        resample = getattr(Image, 'BICUBIC', nearest)
    img_clip = img.resize((clip_size, clip_size), resample=resample)
    img_0_1 = _to_tensor_0_1(img_clip).to(device)

    # Normalize for CLIP forward
    img_norm = _clip_normalize(img_0_1)

    # Baseline prediction
    print("\nComputing baseline prediction...")
    with torch.no_grad():
        image_features = model.encode_image(img_norm)
        text_features = model.encode_text(text)
        emb = torch.cat((image_features, text_features), 1)
        output = linear(emb.float())
        baseline_pred = output.argmax(1).item()
        baseline_conf = F.softmax(output, dim=1)[0].cpu().numpy()

    print(f"Baseline prediction: {baseline_pred} (REAL=0, FAKE=1)")
    print(f"Baseline confidence: REAL={baseline_conf[0]:.4f}, FAKE={baseline_conf[1]:.4f}")

    # Convert original image for display and FFT (use pixel-space tensor)
    original_display = img_0_1[0].detach().cpu().numpy().transpose(1, 2, 0)
    original_fft = compute_fft_spectrum(original_display)

    results = {
        'original': {
            'image': original_display,
            'fft': original_fft,
            'prediction': baseline_pred,
            'confidence': baseline_conf,
            'caption': caption_str
        },
        'attacked': []
    }

    print("\nApplying FGSM attacks (pixel-space)...")
    for epsilon in epsilons:
        print(f"\nEpsilon: {epsilon:.6f}")

        if float(epsilon) == 0.0:
            continue

        # Need gradients w.r.t. pixel tensor
        img_0_1_attack = img_0_1.clone().detach().requires_grad_(True)
        img_norm_attack = _clip_normalize(img_0_1_attack)

        # Forward
        image_features = model.encode_image(img_norm_attack)
        with torch.no_grad():
            text_features = model.encode_text(text)
        emb = torch.cat((image_features, text_features), 1)
        output = linear(emb.float())

        # Targeted to the *true_label* (untargeted would maximize loss; here we keep your original choice)
        loss = F.cross_entropy(output, torch.tensor([true_label], device=device))

        model.zero_grad(set_to_none=True)
        linear.zero_grad(set_to_none=True)
        if img_0_1_attack.grad is not None:
            img_0_1_attack.grad.zero_()
        loss.backward()

        grad = img_0_1_attack.grad.detach()
        adv_0_1 = fgsm_attack_pixel_space(img_0_1_attack.detach(), float(epsilon), grad)
        adv_norm = _clip_normalize(adv_0_1)

        with torch.no_grad():
            image_features_adv = model.encode_image(adv_norm)
            emb_adv = torch.cat((image_features_adv, text_features), 1)
            output_adv = linear(emb_adv.float())
            pred_adv = output_adv.argmax(1).item()
            conf_adv = F.softmax(output_adv, dim=1)[0].cpu().numpy()

        delta = (adv_0_1 - img_0_1).detach()
        stats = _perturbation_stats(delta)
        print(f"  Prediction: {pred_adv}")
        print(f"  Confidence: REAL={conf_adv[0]:.4f}, FAKE={conf_adv[1]:.4f}")
        print(f"  Perturbation stats: L_inf={stats['l_inf']:.6f}, mean|d|={stats['mean_abs']:.6f}, L2={stats['l2']:.4f}")

        perturbed_display = adv_0_1[0].detach().cpu().numpy().transpose(1, 2, 0)
        perturbed_fft = compute_fft_spectrum(perturbed_display)

        perturbation_np = perturbed_display - original_display

        results['attacked'].append({
            'epsilon': float(epsilon),
            'image': perturbed_display,
            'fft': perturbed_fft,
            'perturbation': perturbation_np,
            'prediction': pred_adv,
            'confidence': conf_adv,
            'perturbation_stats': stats,
        })

    return results


def plot_results(results, output_path='results/fgsm_single_image_visualization.png'):
    """
    Plot original and attacked images with their FFT spectrums.

    Args:
        results: results dictionary from attack_single_image
        output_path: path to save plot
    """
    n_attacks = len(results['attacked'])

    # Create figure: rows = 1 (original) + n_attacks, columns = 3 (image, FFT, FFT difference)
    fig = plt.figure(figsize=(18, 5 * (n_attacks + 1)))

    ncols = 3

    # Row 0: Original image
    row = 0

    # Original image
    plt.subplot(n_attacks + 1, ncols, row * ncols + 1)
    plt.imshow(results['original']['image'])
    pred = results['original']['prediction']
    conf = results['original']['confidence']
    plt.title(
        f"Original Image\nPred: {'FAKE' if pred == 1 else 'REAL'} "
        f"(conf: {conf[pred]:.3f})\nε = 0.0",
        fontsize=10,
    )
    plt.axis('off')

    # Original FFT
    plt.subplot(n_attacks + 1, ncols, row * ncols + 2)
    fft_vis = results['original']['fft']
    fft_vis = (fft_vis - fft_vis.min()) / (fft_vis.max() - fft_vis.min() + 1e-8)
    plt.imshow(fft_vis)
    plt.title("FFT Spectrum", fontsize=10)
    plt.axis('off')

    # Empty space for FFT difference (no difference for original)
    plt.subplot(n_attacks + 1, ncols, row * ncols + 3)
    plt.text(0.5, 0.5, 'No Difference', ha='center', va='center', fontsize=12)
    plt.axis('off')

    # Rows 1+: Attacked images
    for i, attack_result in enumerate(results['attacked']):
        row = i + 1
        epsilon = attack_result['epsilon']

        # Perturbed image
        plt.subplot(n_attacks + 1, ncols, row * ncols + 1)
        plt.imshow(attack_result['image'])
        pred = attack_result['prediction']
        conf = attack_result['confidence']
        plt.title(
            f"Attacked Image\nPred: {'FAKE' if pred == 1 else 'REAL'} "
            f"(conf: {conf[pred]:.3f})\nε = {epsilon:.4f}",
            fontsize=10,
        )
        plt.axis('off')

        # Attacked FFT
        plt.subplot(n_attacks + 1, ncols, row * ncols + 2)
        fft_vis = attack_result['fft']
        fft_vis = (fft_vis - fft_vis.min()) / (fft_vis.max() - fft_vis.min() + 1e-8)
        plt.imshow(fft_vis)
        plt.title("FFT Spectrum", fontsize=10)
        plt.axis('off')

        # FFT difference
        plt.subplot(n_attacks + 1, ncols, row * ncols + 3)
        fft_diff = attack_result['fft'] - results['original']['fft']
        fft_diff_vis = np.abs(fft_diff)
        fft_diff_vis = (fft_diff_vis - fft_diff_vis.min()) / (fft_diff_vis.max() - fft_diff_vis.min() + 1e-8)
        plt.imshow(fft_diff_vis)
        plt.title("FFT Difference", fontsize=10)
        plt.axis('off')

    # Add caption at the top
    fig.suptitle(
        f'FGSM Attack Visualization\nCaption: "{results["original"]["caption"]}"',
        fontsize=14,
        fontweight='bold',
        y=0.995,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nVisualization saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize FGSM attack on a single image')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to input image (for local file)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='HuggingFace dataset name (e.g., Hemg/AI-Generated-vs-Real-Images-Datasets)')
    parser.add_argument('--split', type=str, default='train',
                        help='Dataset split to use (default: train)')
    parser.add_argument('--index', type=int, default=0,
                        help='Index of image to load from dataset (default: 0)')

    # NEW: JSON manifest mode
    parser.add_argument('--input_json', type=str, default=None,
                        help='Path to a JSON manifest (records with indices/paths). If set, loads one sample from this manifest.')
    parser.add_argument('--json_index', type=int, default=0,
                        help='Which record to load from --input_json (0-based).')
    parser.add_argument('--json_hf_dataset', type=str, default=None,
                        help='(JSON mode) HF dataset name used as fallback when JSON has no local paths.')
    parser.add_argument('--json_hf_config', type=str, default=None,
                        help='(JSON mode) Optional HF config/subset name.')
    parser.add_argument('--json_hf_split', type=str, default='train',
                        help='(JSON mode) HF split to use for fallback (default: train).')
    parser.add_argument('--json_image_field', type=str, default='image',
                        help='(JSON mode) HF image field name (default: image).')
    parser.add_argument('--json_no_streaming', action='store_true',
                        help='(JSON mode) Use non-streaming HF mode (recommended).')

    parser.add_argument('--filter_label', type=int, default=None, choices=[0, 1],
                        help='Filter dataset by label before indexing: 0=REAL, 1=FAKE')
    parser.add_argument('--true_label', type=int, default=None, choices=[0, 1],
                        help='True label of the image: 0=REAL, 1=FAKE (if not specified, will try to infer from dataset)')
    parser.add_argument('--force_label', type=int, default=None, choices=[0, 1],
                        help='Force the true label regardless of dataset/JSON metadata (0=REAL, 1=FAKE).')

    parser.add_argument('--epsilon_start', type=float, default=0.01,
                        help='Starting epsilon value (default: 0.01)')
    parser.add_argument('--epsilon_end', type=float, default=0.3,
                        help='Ending epsilon value (default: 0.3)')
    parser.add_argument('--epsilon_steps', type=int, default=6,
                        help='Number of epsilon steps (default: 6)')
    parser.add_argument('--output', type=str, default='results/fgsm_single_image_visualization.png',
                        help='Output path for visualization')

    # NEW: allow running without BLIP
    parser.add_argument('--no_blip', action='store_true',
                        help='Disable BLIP captioning (use empty caption)')

    # NEW: allow overriding checkpoint paths now that script lives in a subfolder
    parser.add_argument('--finetune_path', type=str, default=None,
                        help='Path to finetuned CLIP checkpoint (default: <De-Fake>/finetune_clip.pt)')
    parser.add_argument('--linear_path', type=str, default=None,
                        help='Path to linear classifier checkpoint (default: <De-Fake>/clip_linear.pt)')

    args = parser.parse_args()

    # Validate arguments
    n_sources = sum([args.image is not None, args.dataset is not None, args.input_json is not None])
    if n_sources == 0:
        parser.error("Must specify one of: --image, --dataset, --input_json")
    if n_sources > 1:
        parser.error("Cannot specify more than one input source (--image/--dataset/--input_json). Choose one.")

    if args.image is not None and not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    # Load models
    print("Loading CLIP model...")
    model, preprocess = clip.load("ViT-B/32", device=device)

    # Resolve repo root (De-Fake directory) regardless of where script is called from
    script_dir = os.path.dirname(os.path.abspath(__file__))
    defake_dir = os.path.abspath(os.path.join(script_dir, os.pardir))

    # Load fine-tuned CLIP model (optional)
    finetune_path = args.finetune_path or os.path.join(defake_dir, 'finetune_clip.pt')
    if os.path.exists(finetune_path) and os.path.getsize(finetune_path) > 0:
        print("Loading fine-tuned CLIP model...")
        model = torch.load(finetune_path, map_location=device)
        model.eval()
        model = model.to(device)
    else:
        print(f"Warning: '{finetune_path}' is missing or empty. Using base CLIP model instead.")

    # Load linear classifier
    linear_path = args.linear_path or os.path.join(defake_dir, 'clip_linear.pt')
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
        print("BLIP disabled (--no_blip). Using empty caption.")

    # Transform for BLIP
    tform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    epsilons = np.linspace(args.epsilon_start, args.epsilon_end, args.epsilon_steps)

    # Load image based on mode
    if args.input_json is not None:
        img, json_label, identifier, json_prompt = load_image_from_json_manifest(
            args.input_json,
            index_in_json=args.json_index,
            hf_dataset=args.json_hf_dataset,
            hf_config=args.json_hf_config,
            hf_split=args.json_hf_split,
            hf_image_field=args.json_image_field,
            hf_no_streaming=args.json_no_streaming,
        )

        if args.force_label is not None:
            true_label = int(args.force_label)
        elif args.true_label is not None:
            true_label = int(args.true_label)
        elif json_label is not None:
            true_label = int(json_label)
        else:
            true_label = 1
            print("Warning: No label found in JSON/HF, defaulting to FAKE (1)")

        image_source = f"JSON:{args.input_json} (rec={args.json_index}, id={identifier})"

        # Run attack on PIL
        img_input = img
        json_prompt_to_use = json_prompt

    elif args.dataset is not None:
        img, dataset_label = load_image_from_dataset(
            args.dataset,
            args.split,
            args.index,
            args.filter_label
        )

        if args.force_label is not None:
            true_label = int(args.force_label)
        elif args.true_label is not None:
            true_label = int(args.true_label)
        elif dataset_label is not None:
            true_label = int(dataset_label)
            print(f"Using label from dataset: {true_label}")
        else:
            true_label = 1
            print(f"Warning: No label found, defaulting to FAKE (1)")

        image_source = f"{args.dataset} (split: {args.split}, index: {args.index})"
        img_input = img
        json_prompt_to_use = None

    else:
        # Local file
        img_input = args.image
        json_prompt_to_use = None

        if args.force_label is not None:
            true_label = int(args.force_label)
        elif args.true_label is not None:
            true_label = int(args.true_label)
        else:
            if 'fake' in args.image.lower() or 'ai' in args.image.lower():
                true_label = 1
                print(f"Inferred label from filename: FAKE (1)")
            elif 'real' in args.image.lower():
                true_label = 0
                print(f"Inferred label from filename: REAL (0)")
            else:
                true_label = 1
                print(f"Warning: Could not infer label, defaulting to FAKE (1)")

        image_source = args.image

    print("\n" + "="*70)
    print(f"Configuration:")
    print(f"Image source: {image_source}")
    print(f"True label: {true_label} ({'REAL' if true_label == 0 else 'FAKE'})")
    print(f"Epsilon range: [{args.epsilon_start}, {args.epsilon_end}]")
    print(f"Epsilon steps: {args.epsilon_steps}")
    print(f"Epsilon values: {[f'{e:.4f}' for e in epsilons]}")
    print("="*70 + "\n")

    results = attack_single_image(
        img_input, model, linear, blip, preprocess, tform, device,
        epsilons, true_label=true_label, json_prompt=json_prompt_to_use
    )

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    plot_results(results, output_path=args.output)

    # Print summary
    print("\n" + "="*70)
    print("Attack Summary:")
    print("="*70)
    print(f"Original prediction: {results['original']['prediction']} "
          f"({'REAL' if results['original']['prediction'] == 0 else 'FAKE'})")
    print(f"True label: {true_label} ({'REAL' if true_label == 0 else 'FAKE'})")
    print(f"Baseline correct: {results['original']['prediction'] == true_label}")
    print()
    print(f"{'Epsilon':<12} {'Prediction':<12} {'Confidence':<12} {'Attacked?':<12}")
    print("-"*70)

    for attack in results['attacked']:
        pred = attack['prediction']
        conf = attack['confidence'][pred]
        attacked = pred != true_label
        print(f"{attack['epsilon']:<12.4f} {pred:<12} {conf:<12.4f} {'✓' if attacked else '✗':<12}")

    print("="*70)


if __name__ == '__main__':
    main()
