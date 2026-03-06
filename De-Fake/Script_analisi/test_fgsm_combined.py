"""
Combined FGSM testing script: accuracy + FFT spectrum analysis.

This script combines functionality from:
- test_fgsm_iterative.py: accuracy testing under FGSM attack
- fgsm_perturbation_fft_average.py: FFT spectrum analysis of perturbations
"""

import os
import io
import json
import argparse
from typing import Iterator, Optional, Tuple, List
from pathlib import Path

import numpy as np
from tqdm import tqdm
import traceback

import torch
import torch.nn.functional as F
import torch.nn as nn

import clip
from PIL import Image, ImageOps, ImageFile
from torchvision import transforms

from datasets import load_dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Add parent directory to path for blipmodels import
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
if _parent_dir not in os.path.sys.path:
    os.path.sys.path.insert(0, _parent_dir)

# Make BLIP optional
try:
    from blipmodels import blip_decoder  # type: ignore
except Exception as _blip_import_err:
    blip_decoder = None  # type: ignore
    _BLIP_IMPORT_ERROR = _blip_import_err
else:
    _BLIP_IMPORT_ERROR = None


class NeuralNet(nn.Module):
    """MLP classifier used by clip_linear.pt."""

    def __init__(self, input_size: int, hidden_size_list, num_classes: int):
        super().__init__()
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


def iter_images_from_json_manifest(
    json_path: str,
    *,
    subset: Optional[int] = None,
    reverse: bool = False,
    expected_label: Optional[int] = None,
    hf_dataset: Optional[str] = None,
    hf_config: Optional[str] = None,
    hf_split: str = "train",
    hf_image_field: str = "image",
    hf_no_streaming: bool = False,
) -> Iterator[Tuple[Image.Image, Optional[int], str, Optional[str]]]:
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
            streaming=not hf_no_streaming
        )

    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue

        identifier = str(rec.get("id", rec.get("index", i)))
        label = rec.get("label", expected_label)

        # Local path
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

        # HF fallback by index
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
            if label is None and "label" in ex:
                try:
                    label = int(ex.get("label"))
                except Exception:
                    pass

        if pil_img is None:
            continue

        # Extract prompt if available
        prompt = None
        if "extra" in rec and isinstance(rec["extra"], dict):
            if "json" in rec["extra"] and isinstance(rec["extra"]["json"], dict):
                prompt = rec["extra"]["json"].get("prompt")
        if prompt is None:
            prompt = rec.get("prompt")

        yield pil_img.convert("RGB"), (int(label) if label is not None else None), identifier, prompt


def iter_images_from_folder(
    folder: str,
    *,
    subset: Optional[int] = None,
    reverse: bool = False,
    recursive: bool = True,
) -> Iterator[Tuple[Image.Image, Optional[int], str, Optional[str]]]:
    root = Path(folder)
    if not root.exists():
        return

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    if root.is_file():
        files = [root]
    else:
        if recursive:
            files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in exts]
        else:
            files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts]

    files.sort(key=lambda p: str(p))
    if reverse:
        files = list(reversed(files))
    if subset is not None:
        files = files[:subset]

    for p in files:
        try:
            yield _safe_open_image_rgb(str(p)), None, p.name, None
        except Exception:
            continue


def _clip_preprocess_pixel_0_1(pil_img: Image.Image, device: torch.device, size: int = 224) -> torch.Tensor:
    if hasattr(Image, 'Resampling'):
        resample = Image.Resampling.BICUBIC
    else:
        resample = getattr(Image, 'BICUBIC', getattr(Image, 'NEAREST', 0))
    img_resized = pil_img.resize((size, size), resample=resample)
    return transforms.ToTensor()(img_resized).unsqueeze(0).to(device)


def _clip_normalize(img_0_1: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img_0_1.device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img_0_1.device).view(1, 3, 1, 1)
    return (img_0_1 - mean) / std


def fgsm_attack_pixel_space(img_0_1: torch.Tensor, epsilon: float, grad: torch.Tensor) -> torch.Tensor:
    adv = img_0_1 + epsilon * grad.sign()
    return adv.clamp(0.0, 1.0)


def compute_fft_log_spectrum(delta_rgb: np.ndarray) -> np.ndarray:
    """Compute per-channel log FFT magnitude spectrum.

    Args:
        delta_rgb: float array [H,W,3] (signed or abs)

    Returns:
        spectrum: float array [H,W,3] (log magnitude)
    """
    out = []
    for c in range(3):
        f = np.fft.fft2(delta_rgb[:, :, c])
        f = np.fft.fftshift(f)
        mag = np.abs(f)
        out.append(np.log(mag + 1e-10))
    return np.stack(out, axis=2)


def normalize_to_minus1_1(arr: np.ndarray) -> np.ndarray:
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx - mn < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn) * 2.0 - 1.0).astype(np.float32)


def _format_epsilon_for_filename(eps: float) -> str:
    """Stable epsilon string for filenames."""
    s = f"{float(eps):.10f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _build_epsilon_list(
    epsilon: float,
    epsilon_start: Optional[float],
    epsilon_end: Optional[float],
    epsilon_steps: Optional[int],
) -> List[float]:
    # Range mode if any range arg is provided
    range_mode = any(v is not None for v in (epsilon_start, epsilon_end, epsilon_steps))
    if not range_mode:
        if epsilon < 0:
            raise SystemExit("Error: --epsilon must be >= 0")
        return [float(epsilon)]

    if epsilon_start is None or epsilon_end is None or epsilon_steps is None:
        raise SystemExit("Error: when using epsilon range you must set --epsilon_start, --epsilon_end and --epsilon_steps")

    if epsilon_steps < 1:
        raise SystemExit("Error: --epsilon_steps must be >= 1")
    if epsilon_start < 0 or epsilon_end < 0:
        raise SystemExit("Error: epsilon values must be >= 0")
    if epsilon_start > epsilon_end:
        raise SystemExit("Error: --epsilon_start must be <= --epsilon_end")

    eps = np.linspace(float(epsilon_start), float(epsilon_end), int(epsilon_steps), dtype=np.float64)

    # De-dup within numerical tolerance
    out: List[float] = []
    for v in eps.tolist():
        if not out or abs(out[-1] - float(v)) > 1e-15:
            out.append(float(v))
    return out


def build_iterator(args):
    """Build input iterator based on args."""
    total_planned = args.max_samples

    if args.folder is not None:
        recursive = True
        if args.no_recursive:
            recursive = False
        elif args.recursive:
            recursive = True

        root = Path(args.folder)
        if not root.exists():
            raise SystemExit(f"Error: Folder does not exist: {args.folder}")

        # Pre-check: count images
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        if root.is_file():
            n_total = 1 if root.suffix.lower() in exts else 0
        elif root.is_dir():
            if recursive:
                n_total = sum(1 for p in root.rglob('*') if p.is_file() and p.suffix.lower() in exts)
            else:
                n_total = sum(1 for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts)
        else:
            n_total = 0

        print(f"Folder: {args.folder}")
        print(f"  Total images found: {n_total}")
        print(f"  Recursive: {recursive}")

        if n_total == 0:
            raise SystemExit(f"Error: No images found in '{args.folder}'")

        iterator = iter_images_from_folder(
            args.folder,
            subset=args.max_samples,
            reverse=args.reverse,
            recursive=recursive,
        )
        return iterator, total_planned

    if args.input_json is not None:
        if not os.path.exists(args.input_json):
            raise SystemExit(f"Error: JSON manifest does not exist: {args.input_json}")

        print(f"Loading JSON manifest: {args.input_json}")
        iterator = iter_images_from_json_manifest(
            args.input_json,
            subset=args.max_samples,
            reverse=args.reverse,
            expected_label=args.filter_label,
            hf_dataset=args.dataset,
            hf_config=args.json_hf_config,
            hf_split=args.split,
            hf_image_field=args.json_image_field,
            hf_no_streaming=args.json_no_streaming,
        )
        return iterator, total_planned

    # HF dataset direct
    config = args.json_hf_config
    print(f"Loading HuggingFace dataset: {args.dataset}")
    print(f"  Config: {config if config else '(default)'}")
    print(f"  Split: {args.split}")
    print(f"  Streaming: {not args.no_streaming}")

    try:
        ds = load_dataset(args.dataset, config, split=args.split, streaming=not args.no_streaming)
    except ValueError as e:
        if "Config name is missing" in str(e) or "available configs" in str(e).lower():
            print(f"\nError: {e}")
            print(f"\nHint: This dataset requires a config. Use --json_hf_config <name>")
            raise SystemExit(1)
        raise

    if not args.no_streaming:
        print(f"  Will fetch up to {args.max_samples if args.max_samples else 'all'} samples")
    else:
        print(f"  Dataset has {len(ds)} samples")
        print(f"  Will process: {min(len(ds), args.max_samples) if args.max_samples else len(ds)} samples")

    def _hf_iter():
        n = 0
        if args.no_streaming:
            end = len(ds) if args.max_samples is None else min(len(ds), args.max_samples)
            indices = range(end)
            if args.reverse:
                indices = reversed(list(indices))
            for i in indices:
                ex = ds[i]
                field = 'image' if 'image' in ex else _pick_first_existing_field(ex, ['image', 'png', 'jpg', 'img'])
                try:
                    img = _load_image_any(ex.get(field)).convert('RGB')
                except Exception:
                    continue
                label = int(ex['label']) if 'label' in ex and ex['label'] is not None else None
                prompt = ex.get('prompt', None)
                yield img, label, str(i), prompt
        else:
            for i, ex in enumerate(ds):
                if args.max_samples is not None and n >= args.max_samples:
                    break
                field = 'image' if 'image' in ex else _pick_first_existing_field(ex, ['image', 'png', 'jpg', 'img'])
                try:
                    img = _load_image_any(ex.get(field)).convert('RGB')
                except Exception:
                    continue
                label = int(ex['label']) if 'label' in ex and ex['label'] is not None else None
                prompt = ex.get('prompt', None)
                yield img, label, str(i), prompt
                n += 1

    return _hf_iter(), total_planned


def test_with_fgsm_combined(
    model,
    linear,
    blip,
    tform,
    device,
    epsilon_value: float,
    args,
    compute_fft: bool = True,
):
    """
    Combined FGSM testing: accuracy + FFT spectrum.

    Returns:
        dict with keys: accuracy, total, correct, skipped, avg_spec, per_sample_linf
    """
    iterator, total_planned = build_iterator(args)

    # Accumulators
    correct = 0
    total = 0
    skipped = 0
    per_sample_linf = []
    
    # FFT accumulators
    sum_spec = None
    fft_count = 0

    use_blip = not args.no_blip and blip is not None

    pbar = tqdm(total=total_planned, desc=f'ε={epsilon_value:g}')

    for img, label, identifier, json_prompt in iterator:
        try:
            # Determine true label
            if args.force_label is not None:
                true_label = int(args.force_label)
            elif label is not None:
                true_label = int(label)
            elif args.filter_label is not None:
                true_label = int(args.filter_label)
            else:
                true_label = 1  # default FAKE

            # Caption generation
            caption_str = ""
            if use_blip:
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
                # Use JSON prompt if available
                if json_prompt:
                    caption_str = json_prompt
                else:
                    caption_str = ""

            # Tokenize caption
            text = clip.tokenize([caption_str], truncate=True).to(device)

            # Prepare pixel tensor
            img_0_1 = _clip_preprocess_pixel_0_1(img, device)
            img_0_1.requires_grad_(True)
            img_norm = _clip_normalize(img_0_1)

            # Get text features
            with torch.no_grad():
                text_features = model.encode_text(text)

            if epsilon_value > 0:
                # Forward pass with gradient
                image_features = model.encode_image(img_norm)
                emb = torch.cat((image_features, text_features), 1)
                output = linear(emb.float())

                # Loss
                loss = F.cross_entropy(output, torch.tensor([true_label], device=device))

                # Zero gradients
                model.zero_grad(set_to_none=True)
                linear.zero_grad(set_to_none=True)
                if img_0_1.grad is not None:
                    img_0_1.grad.zero_()

                # Backprop
                loss.backward()

                # FGSM attack in pixel space
                grad = img_0_1.grad.detach()
                adv_0_1 = fgsm_attack_pixel_space(img_0_1.detach(), float(epsilon_value), grad)
                
                # Compute perturbation delta
                delta = (adv_0_1 - img_0_1.detach())
                per_sample_linf.append(float(delta.abs().max().item()))

                # FFT spectrum computation
                if compute_fft:
                    delta_mode = getattr(args, 'delta_mode', 'abs')
                    if delta_mode == 'abs':
                        delta_fft = delta.abs()
                    else:
                        delta_fft = delta

                    delta_np = delta_fft[0].detach().cpu().numpy().transpose(1, 2, 0)  # HWC
                    spec = compute_fft_log_spectrum(delta_np)
                    spec_n = normalize_to_minus1_1(spec)

                    if sum_spec is None:
                        sum_spec = np.zeros_like(spec_n, dtype=np.float64)

                    sum_spec += spec_n.astype(np.float64)
                    fft_count += 1

                # Re-classify with adversarial image
                adv_norm = _clip_normalize(adv_0_1)
                with torch.no_grad():
                    image_features_adv = model.encode_image(adv_norm)
                    emb_adv = torch.cat((image_features_adv, text_features), 1)
                    output_adv = linear(emb_adv.float())
                    predict = output_adv.argmax(1).item()

            else:
                # No attack (baseline)
                with torch.no_grad():
                    image_features = model.encode_image(img_norm)
                    emb = torch.cat((image_features, text_features), 1)
                    output = linear(emb.float())
                    predict = output.argmax(1).item()

            # Check prediction
            if predict == true_label:
                correct += 1
            total += 1
            pbar.update(1)

        except Exception as e:
            skipped += 1
            if args.debug:
                print(f"[debug] Skipping {identifier}: {type(e).__name__}: {e}")
                if args.debug:
                    traceback.print_exc(limit=3)
            pbar.update(1)
            continue

    pbar.close()

    if total == 0:
        raise SystemExit('No images were successfully processed.')

    accuracy = correct / total if total > 0 else 0.0
    avg_spec = (sum_spec / float(fft_count)).astype(np.float32) if fft_count > 0 else None

    return {
        'accuracy': accuracy,
        'total': total,
        'correct': correct,
        'skipped': skipped,
        'avg_spec': avg_spec,
        'fft_count': fft_count,
        'per_sample_linf': per_sample_linf,
    }


def plot_accuracy_results(epsilons, accuracies, output_path='results/fgsm_accuracy_plot.png'):
    """Plot accuracy vs epsilon."""
    try:
        import matplotlib.pyplot as plt
        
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
        print(f"Accuracy plot saved to: {output_path}")
    except Exception as e:
        print(f"Warning: Could not create accuracy plot: {e}")


def plot_fft_single(avg_spec, epsilon_value, count, skipped, delta_mode, output_path):
    """Create visualization for single epsilon FFT spectrum."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        vis = (avg_spec + 1.0) / 2.0
        vis_gray = np.mean(vis, axis=2)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        ax1.imshow(np.clip(vis, 0, 1))
        ax1.set_title(f'Average FGSM delta FFT (RGB)\neps={epsilon_value:g}, mode={delta_mode}')
        ax1.axis('off')

        vis_gray_log = vis_gray + 1e-10
        vmin_log = np.percentile(vis_gray_log[vis_gray_log > 0], 1) if np.any(vis_gray_log > 0) else 1e-10
        vmax_log = np.max(vis_gray_log)

        im = ax2.imshow(vis_gray_log, cmap='hot', norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
        ax2.set_title(f'Average FGSM delta FFT (hot, log scale)\nN={count}, skipped={skipped}')
        ax2.axis('off')

        cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label('Normalized Magnitude (log)', rotation=270, labelpad=15)

        plt.tight_layout()
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        return True
    except Exception as e:
        print(f"Warning: Could not create FFT plot: {e}")
        return False


def plot_fft_comparison(results, args):
    """Create comparative visualization for multiple epsilons."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        n_eps = len(results)
        fig, axes = plt.subplots(2, n_eps, figsize=(5 * n_eps, 10))

        # Ensure axes is always 2D
        if n_eps == 1:
            axes = axes.reshape(2, 1)

        for idx, res in enumerate(results):
            if res['avg_spec'] is None:
                continue

            eps_val = res['epsilon']
            avg_spec = res['avg_spec']
            vis = (avg_spec + 1.0) / 2.0
            vis_gray = np.mean(vis, axis=2)

            # Top row: RGB visualization
            axes[0, idx].imshow(np.clip(vis, 0, 1))
            axes[0, idx].set_title(f'ε = {eps_val:g}\n(RGB)', fontsize=10)
            axes[0, idx].axis('off')

            # Bottom row: Grayscale log scale
            vis_gray_log = vis_gray + 1e-10
            vmin_log = np.percentile(vis_gray_log[vis_gray_log > 0], 1) if np.any(vis_gray_log > 0) else 1e-10
            vmax_log = np.max(vis_gray_log)

            im = axes[1, idx].imshow(vis_gray_log, cmap='hot', norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
            axes[1, idx].set_title(f'ε = {eps_val:g}\n(Log scale)', fontsize=10)
            axes[1, idx].axis('off')

            # Add colorbar only to the last subplot in bottom row
            if idx == n_eps - 1:
                cbar = plt.colorbar(im, ax=axes[1, idx], fraction=0.046, pad=0.04)
                cbar.set_label('Magnitude (log)', rotation=270, labelpad=15)

        delta_mode = getattr(args, 'delta_mode', 'abs')
        fig.suptitle(f'FGSM Delta FFT Comparison - {n_eps} epsilon values\n'
                    f'Mode: {delta_mode}, Samples: {results[0]["total"]}',
                    fontsize=14, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        tag = args.tag or ''
        tag = f'_{tag}' if tag else ''
        start_s = _format_epsilon_for_filename(results[0]['epsilon'])
        end_s = _format_epsilon_for_filename(results[-1]['epsilon'])
        out_comparison = os.path.join(args.output_dir,
                                    f'fgsm_combined_fft_comparison_eps{start_s}_to_{end_s}_steps{n_eps}{tag}.png')
        plt.savefig(out_comparison, dpi=200, bbox_inches='tight')
        plt.close()

        print(f"FFT comparison plot saved to: {out_comparison}")
        return out_comparison
    except Exception as e:
        print(f"Warning: Could not create FFT comparison plot: {e}")
        if args.debug:
            traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Combined FGSM testing: accuracy + FFT spectrum analysis."
    )

    # Input selection
    parser.add_argument('--folder', type=str, default=None,
                        help='Local folder of images.')
    parser.add_argument('--dataset', type=str, default=None,
                        help='HuggingFace dataset name.')
    parser.add_argument('--split', type=str, default='train',
                        help='Dataset split (default: train).')
    parser.add_argument('--input_json', type=str, default=None,
                        help='JSON manifest of records.')
    parser.add_argument('--json_hf_config', type=str, default=None,
                        help='HF config/subset name.')
    parser.add_argument('--json_image_field', type=str, default='image',
                        help='HF image field for JSON fallback.')
    parser.add_argument('--json_no_streaming', action='store_true',
                        help='Use non-streaming HF mode.')
    parser.add_argument('--no_streaming', action='store_true',
                        help='In dataset mode, use non-streaming.')

    parser.add_argument('--max_samples', type=int, default=100,
                        help='Max number of images to process (default: 100).')
    parser.add_argument('--reverse', '-r', action='store_true',
                        help='Use last subset (reverse order).')
    parser.add_argument('--recursive', action='store_true',
                        help='In folder mode, search recursively.')
    parser.add_argument('--no_recursive', action='store_true',
                        help='In folder mode, disable recursive search.')

    parser.add_argument('--debug', action='store_true',
                        help='Print per-sample errors.')
    parser.add_argument('--no_blip', action='store_true',
                        help='Disable BLIP captioning.')

    # Attack params
    parser.add_argument('--epsilon', type=float, default=0.01,
                        help='FGSM epsilon (default: 0.01).')
    parser.add_argument('--epsilon_start', type=float, default=None,
                        help='Start epsilon for range.')
    parser.add_argument('--epsilon_end', type=float, default=None,
                        help='End epsilon for range.')
    parser.add_argument('--epsilon_steps', type=int, default=None,
                        help='Number of epsilon steps.')

    parser.add_argument('--filter_label', type=int, default=None, choices=[0, 1],
                        help='Filter by label (0=REAL, 1=FAKE).')
    parser.add_argument('--force_label', type=int, default=None, choices=[0, 1],
                        help='Force ground-truth label for all samples.')

    parser.add_argument('--delta_mode', type=str, default='abs', choices=['abs', 'signed'],
                        help='FFT delta mode: abs or signed (default: abs).')

    # Model paths
    parser.add_argument('--finetune_path', type=str, default=None,
                        help='Finetuned CLIP checkpoint.')
    parser.add_argument('--linear_path', type=str, default=None,
                        help='Linear classifier checkpoint.')

    # Output
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory for outputs (default: results).')
    parser.add_argument('--tag', type=str, default=None,
                        help='Optional tag for output filenames.')

    # Feature flags
    parser.add_argument('--no_fft', action='store_true',
                        help='Skip FFT spectrum computation (accuracy only).')

    args = parser.parse_args()

    # Build epsilon list
    eps_list = _build_epsilon_list(args.epsilon, args.epsilon_start, args.epsilon_end, args.epsilon_steps)
    if len(eps_list) > 1:
        print(f"Running multi-epsilon mode: {len(eps_list)} epsilons from {eps_list[0]:g} to {eps_list[-1]:g}")

    # Validate input mode
    mode_count = sum([args.folder is not None, args.dataset is not None, args.input_json is not None])
    if mode_count == 0:
        raise SystemExit('Please specify one of: --folder, --dataset, --input_json')

    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    defake_dir = os.path.abspath(os.path.join(script_dir, os.pardir))

    finetune_path = args.finetune_path or os.path.join(defake_dir, 'finetune_clip.pt')
    linear_path = args.linear_path or os.path.join(defake_dir, 'clip_linear.pt')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load CLIP model
    print('Loading CLIP model...')
    model, _preprocess = clip.load('ViT-B/32', device=device)

    if os.path.exists(finetune_path) and os.path.getsize(finetune_path) > 0:
        print(f'Loading fine-tuned CLIP model: {finetune_path}')
        model = torch.load(finetune_path, map_location=device)
        model.eval()
        model = model.to(device)
    else:
        print(f"Warning: '{finetune_path}' missing/empty. Using base CLIP.")

    if not (os.path.exists(linear_path) and os.path.getsize(linear_path) > 0):
        raise FileNotFoundError(f"Linear classifier checkpoint missing/empty: {linear_path}")

    print(f'Loading linear classifier: {linear_path}')
    linear = torch.load(linear_path, map_location=device)
    linear.eval()
    linear = linear.to(device)

    # Load BLIP model (optional)
    blip = None
    tform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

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
        print("BLIP disabled. Using JSON prompts or empty captions.")

    print("\n" + "="*70)
    print("Testing Configuration:")
    if args.folder:
        print(f"Input: Folder = {args.folder}")
    elif args.input_json:
        print(f"Input: JSON manifest = {args.input_json}")
    elif args.dataset:
        print(f"Input: Dataset = {args.dataset}")
    print(f"Samples: {args.max_samples}")
    print(f"Epsilon range: {eps_list[0]:g} to {eps_list[-1]:g} ({len(eps_list)} steps)")
    print(f"Force label: {args.force_label if args.force_label is not None else 'None'}")
    print(f"FFT computation: {'Disabled' if args.no_fft else 'Enabled'}")
    print("="*70 + "\n")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Run tests for each epsilon
    results = []
    for eps in eps_list:
        print(f"\n{'='*70}")
        print(f"Testing epsilon = {eps:g}")
        print('='*70)

        result = test_with_fgsm_combined(
            model, linear, blip, tform, device,
            float(eps), args,
            compute_fft=not args.no_fft
        )

        result['epsilon'] = float(eps)
        results.append(result)

        print(f"Epsilon: {eps:g}")
        print(f"  Accuracy: {result['accuracy']:.4f} ({result['correct']}/{result['total']})")
        if not args.no_fft and result['avg_spec'] is not None:
            print(f"  FFT samples: {result['fft_count']}")
            print(f"  L∞ mean: {np.mean(result['per_sample_linf']):.6f}")
            print(f"  L∞ max: {np.max(result['per_sample_linf']):.6f}")

    # Save individual epsilon results
    tag = args.tag or ''
    tag = f'_{tag}' if tag else ''

    for res in results:
        eps_str = _format_epsilon_for_filename(res['epsilon'])
        
        # Save FFT spectrum if computed
        if not args.no_fft and res['avg_spec'] is not None:
            out_npy = os.path.join(args.output_dir, f'fgsm_combined_fft_eps{eps_str}{tag}.npy')
            np.save(out_npy, res['avg_spec'])
            
            out_png = os.path.join(args.output_dir, f'fgsm_combined_fft_eps{eps_str}{tag}.png')
            plot_fft_single(
                res['avg_spec'],
                res['epsilon'],
                res['fft_count'],
                res['skipped'],
                args.delta_mode,
                out_png
            )
            res['out_npy'] = out_npy
            res['out_png'] = out_png

    # Save combined results JSON
    combined_results = {
        'epsilons': [r['epsilon'] for r in results],
        'accuracies': [r['accuracy'] for r in results],
        'correct_counts': [r['correct'] for r in results],
        'total_samples': [r['total'] for r in results],
        'skipped': [r['skipped'] for r in results],
        'input': {
            'folder': args.folder,
            'dataset': args.dataset,
            'split': args.split,
            'input_json': args.input_json,
            'max_samples': args.max_samples,
        },
        'config': {
            'force_label': args.force_label,
            'filter_label': args.filter_label,
            'delta_mode': args.delta_mode,
            'no_blip': args.no_blip,
            'no_fft': args.no_fft,
        },
        'detailed_results': results,
    }

    start_s = _format_epsilon_for_filename(eps_list[0])
    end_s = _format_epsilon_for_filename(eps_list[-1])
    out_json = os.path.join(args.output_dir, f'fgsm_combined_eps{start_s}_to_{end_s}_steps{len(eps_list)}{tag}.json')
    
    # Remove non-serializable numpy arrays from detailed results before saving
    for r in combined_results['detailed_results']:
        if 'avg_spec' in r:
            r['avg_spec'] = str(r.get('out_npy', 'not saved'))
        if 'per_sample_linf' in r:
            r['linf_mean'] = float(np.mean(r['per_sample_linf'])) if r['per_sample_linf'] else None
            r['linf_max'] = float(np.max(r['per_sample_linf'])) if r['per_sample_linf'] else None
            del r['per_sample_linf']

    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(combined_results, f, indent=2)

    print(f"\n{'='*70}")
    print("Results saved:")
    print(f"  Combined JSON: {out_json}")

    # Plot accuracy
    out_acc_plot = os.path.join(args.output_dir, f'fgsm_combined_accuracy_eps{start_s}_to_{end_s}{tag}.png')
    plot_accuracy_results(combined_results['epsilons'], combined_results['accuracies'], out_acc_plot)

    # Plot FFT comparison if multiple epsilons
    if len(results) > 1 and not args.no_fft:
        plot_fft_comparison(results, args)

    # Print summary
    print("\n" + "="*70)
    print("FGSM Combined Results Summary:")
    print("="*70)
    print(f"{'Epsilon':<12} {'Accuracy':<12} {'Correct':<12} {'Total':<12}")
    print("-"*70)
    for r in results:
        print(f"{r['epsilon']:<12.6f} {r['accuracy']:<12.4f} {r['correct']:<12} {r['total']:<12}")
    print("="*70)

    # Calculate accuracy drop
    baseline_acc = results[0]['accuracy']
    final_acc = results[-1]['accuracy']
    acc_drop = baseline_acc - final_acc
    acc_drop_pct = (acc_drop / baseline_acc * 100) if baseline_acc > 0 else 0

    print(f"\nBaseline Accuracy (ε={eps_list[0]:g}): {baseline_acc:.4f}")
    print(f"Final Accuracy (ε={eps_list[-1]:g}): {final_acc:.4f}")
    print(f"Accuracy Drop: {acc_drop:.4f} ({acc_drop_pct:.2f}%)")
    print("="*70)


if __name__ == '__main__':
    main()
