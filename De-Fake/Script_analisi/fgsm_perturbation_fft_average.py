import os
import io
import json
import argparse
from typing import Iterator, Optional, Tuple, List
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torch.nn as nn

import clip
from PIL import Image, ImageOps, ImageFile
from torchvision import transforms

from datasets import load_dataset


ImageFile.LOAD_TRUNCATED_IMAGES = True


class NeuralNet(nn.Module):
    """MLP classifier used by clip_linear.pt.

    The checkpoint was likely saved with torch.save(model) (pickled), so the class
    definition must be importable at load time.
    """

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
) -> Iterator[Tuple[Image.Image, Optional[int], str]]:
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

        # Extract prompt if available (for fallback when BLIP is not available)
        prompt = None
        if "extra" in rec and isinstance(rec["extra"], dict):
            if "json" in rec["extra"] and isinstance(rec["extra"]["json"], dict):
                prompt = rec["extra"]["json"].get("prompt")
        if prompt is None:
            prompt = rec.get("prompt")  # fallback: direct field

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
        delta_rgb: float array [H,W,3] (signed or abs), recommended in [-1,1]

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
    """Stable epsilon string for filenames.

    Uses a fixed precision then trims trailing zeros to avoid float artifacts.
    Example: 0.001 -> "0.001", 0.01 -> "0.01".
    """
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
    if epsilon_steps == 1 and abs(float(epsilon_start) - float(epsilon_end)) > 1e-12:
        raise SystemExit("Error: with --epsilon_steps 1 you must have epsilon_start == epsilon_end")

    eps = np.linspace(float(epsilon_start), float(epsilon_end), int(epsilon_steps), dtype=np.float64)

    # De-dup within numerical tolerance (can happen if start==end or very small ranges)
    out: List[float] = []
    for v in eps.tolist():
        if not out or abs(out[-1] - float(v)) > 1e-15:
            out.append(float(v))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="FGSM attack: accumulate average FFT spectrum of the pixel perturbation (adv-clean)."
    )

    # Input selection (one of)
    parser.add_argument('--folder', type=str, default=None,
                        help='Local folder of images. If set, uses this folder as input.')
    parser.add_argument('--dataset', type=str, default=None,
                        help='HuggingFace dataset name (used in dataset mode or as JSON fallback).')
    parser.add_argument('--config', type=str, default=None,
                        help='HuggingFace dataset config/subset (e.g., "Regular" for dragon).')
    parser.add_argument('--split', type=str, default='train',
                        help='Dataset split (default: train).')

    parser.add_argument('--input_json', type=str, default=None,
                        help='JSON manifest of records (indices/paths).')
    parser.add_argument('--json_hf_config', type=str, default=None,
                        help='Optional HF config/subset name for JSON fallback.')
    parser.add_argument('--json_image_field', type=str, default='image',
                        help='HF image field for JSON fallback (default: image; dragon uses png).')
    parser.add_argument('--json_no_streaming', action='store_true',
                        help='Use non-streaming HF mode (recommended for random access by index).')
    parser.add_argument('--no_streaming', action='store_true',
                        help='In --dataset mode, use non-streaming HF download (allows random access).')

    parser.add_argument('--subset', type=int, default=100,
                        help='Max number of images to process (default: 100).')
    parser.add_argument('--reverse', '-r', action='store_true',
                        help='Use last subset (reverse order).')
    parser.add_argument('--recursive', action='store_true',
                        help='In --folder mode, search images recursively (default: on).')
    parser.add_argument('--no_recursive', action='store_true',
                        help='In --folder mode, disable recursive search.')

    parser.add_argument('--debug', action='store_true',
                        help='Print per-sample errors and extra diagnostics.')
    
    parser.add_argument('--no_blip', action='store_true',
                        help='(Not used in this script - kept for consistency) This script always uses prompts from JSON when available.')

    # Attack params
    parser.add_argument('--epsilon', type=float, default=0.01,
                        help='FGSM epsilon in pixel space [0,1] (default: 0.01).')
    parser.add_argument('--epsilon_start', type=float, default=None,
                        help='If set (with --epsilon_end/--epsilon_steps), run multiple epsilons from start to end (inclusive).')
    parser.add_argument('--epsilon_end', type=float, default=None,
                        help='End epsilon for multi-epsilon run (inclusive).')
    parser.add_argument('--epsilon_steps', type=int, default=None,
                        help='Number of epsilon values between start and end (inclusive).')

    parser.add_argument('--force_label', type=int, default=1, choices=[0, 1],
                        help='Ground-truth label used for loss (default: 1=FAKE).')

    parser.add_argument('--delta_mode', type=str, default='abs', choices=['abs', 'signed'],
                        help='Use abs(adv-clean) or signed delta (default: abs).')

    # Model paths (robust to running from Script_analisi/)
    parser.add_argument('--finetune_path', type=str, default=None,
                        help='Finetuned CLIP checkpoint (default: <De-Fake>/finetune_clip.pt).')
    parser.add_argument('--linear_path', type=str, default=None,
                        help='Linear classifier checkpoint (default: <De-Fake>/clip_linear.pt).')

    # Output
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory for outputs (default: results).')
    parser.add_argument('--tag', type=str, default=None,
                        help='Optional tag added to output filenames.')

    args = parser.parse_args()

    eps_list = _build_epsilon_list(args.epsilon, args.epsilon_start, args.epsilon_end, args.epsilon_steps)
    if len(eps_list) > 1 and args.epsilon is not None:
        print(f"Running multi-epsilon mode: {len(eps_list)} epsilons from {eps_list[0]:g} to {eps_list[-1]:g}")

    # Validate input mode
    mode_count = sum([args.folder is not None, args.dataset is not None, args.input_json is not None])
    if mode_count == 0:
        raise SystemExit('Please specify one of: --folder, --dataset, --input_json')
    if args.input_json is not None and args.dataset is None:
        # In JSON mode we can still work if all records contain local paths, but HF fallback needs dataset name.
        print('Note: --input_json provided without --dataset. HF fallback by index will be disabled.')

    # Resolve De-Fake dir for defaults
    script_dir = os.path.dirname(os.path.abspath(__file__))
    defake_dir = os.path.abspath(os.path.join(script_dir, os.pardir))

    finetune_path = args.finetune_path or os.path.join(defake_dir, 'finetune_clip.pt')
    linear_path = args.linear_path or os.path.join(defake_dir, 'clip_linear.pt')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load CLIP base model + preprocess
    print('Loading CLIP model...')
    base_model, _preprocess = clip.load('ViT-B/32', device=device)

    model = base_model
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

    def build_iterator():
        """Rebuild the input iterator (needed because iterators are consumed)."""
        total_planned = args.subset
        if args.folder is not None:
            recursive = True
            if args.no_recursive:
                recursive = False
            elif args.recursive:
                recursive = True

            root = Path(args.folder)
            if not root.exists():
                raise SystemExit(f"Error: Folder does not exist: {args.folder}")

            # Pre-check: count images before building iterator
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
            print(f"  Exists: {root.exists()}")
            print(f"  Recursive: {recursive}")
            print(f"  Total images found: {n_total}")
            print(f"  Supported extensions: {', '.join(sorted(exts))}")

            if n_total == 0:
                raise SystemExit(
                    f"\nError: No images found in '{args.folder}'.\n"
                    f"  Recursive mode: {recursive}\n"
                    f"  Supported extensions: {', '.join(sorted(exts))}\n"
                    f"Hint: Check the path is correct and contains image files."
                )

            iterator = iter_images_from_folder(
                args.folder,
                subset=args.subset,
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
                subset=args.subset,
                reverse=args.reverse,
                expected_label=args.json_expected_label if hasattr(args, 'json_expected_label') else None,
                hf_dataset=args.dataset,
                hf_config=args.json_hf_config,
                hf_split=args.split,
                hf_image_field=args.json_image_field,
                hf_no_streaming=args.json_no_streaming,
            )
            return iterator, total_planned

        # HF dataset direct
        config = args.config
        print(f"Loading HuggingFace dataset: {args.dataset}")
        print(f"  Config: {config if config else '(default)'}")
        print(f"  Split: {args.split}")
        print(f"  Streaming: {not args.no_streaming}")

        try:
            ds = load_dataset(args.dataset, config, split=args.split, streaming=not args.no_streaming)
        except ValueError as e:
            if "Config name is missing" in str(e) or "available configs" in str(e).lower():
                print(f"\nError: {e}")
                print(f"\nHint: This dataset requires a config. Use --config <name>")
                print(f"Example: --dataset {args.dataset} --config Regular")
                raise SystemExit(1)
            raise

        if not args.no_streaming:
            print(f"  Will fetch up to {args.subset if args.subset else 'all'} samples")
        else:
            print(f"  Dataset has {len(ds)} samples")
            print(f"  Will process: {min(len(ds), args.subset) if args.subset else len(ds)} samples")

        def _hf_iter():
            n = 0
            if args.no_streaming:
                end = len(ds) if args.subset is None else min(len(ds), args.subset)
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
                    yield img, (int(ex['label']) if 'label' in ex and ex['label'] is not None else None), str(i), None
            else:
                for i, ex in enumerate(ds):
                    if args.subset is not None and n >= args.subset:
                        break
                    field = 'image' if 'image' in ex else _pick_first_existing_field(ex, ['image', 'png', 'jpg', 'img'])
                    try:
                        img = _load_image_any(ex.get(field)).convert('RGB')
                    except Exception:
                        continue
                    yield img, (int(ex['label']) if 'label' in ex and ex['label'] is not None else None), str(i), None
                    n += 1

        return _hf_iter(), total_planned

    def run_for_epsilon(epsilon_value: float):
        iterator, total_planned = build_iterator()

        # Accumulators
        sum_spec = None
        count = 0
        skipped = 0
        per_sample_linf = []

        pbar = tqdm(total=total_planned, desc=f'Images (eps={epsilon_value:g})')

        for img, _label, identifier, json_prompt in iterator:
            try:
                # Prepare pixel tensor and normalize
                img_0_1 = _clip_preprocess_pixel_0_1(img, device)
                img_0_1.requires_grad_(True)
                img_norm = _clip_normalize(img_0_1)

                # Caption: use prompt from JSON if available, otherwise empty
                caption_str = json_prompt if json_prompt else ""
                text = clip.tokenize([caption_str], truncate=True).to(device)
                with torch.no_grad():
                    text_features = model.encode_text(text)

                image_features = model.encode_image(img_norm)
                emb = torch.cat((image_features, text_features), 1)
                output = linear(emb.float())

                true_label = int(args.force_label)
                loss = F.cross_entropy(output, torch.tensor([true_label], device=device))

                model.zero_grad(set_to_none=True)
                linear.zero_grad(set_to_none=True)
                if img_0_1.grad is not None:
                    img_0_1.grad.zero_()
                loss.backward()

                grad = img_0_1.grad.detach()
                adv_0_1 = fgsm_attack_pixel_space(img_0_1.detach(), float(epsilon_value), grad)

                delta = (adv_0_1 - img_0_1.detach())  # (1,3,H,W)
                per_sample_linf.append(float(delta.abs().max().item()))

                if args.delta_mode == 'abs':
                    delta = delta.abs()

                delta_np = delta[0].detach().cpu().numpy().transpose(1, 2, 0)  # HWC

                spec = compute_fft_log_spectrum(delta_np)
                spec_n = normalize_to_minus1_1(spec)

                if sum_spec is None:
                    sum_spec = np.zeros_like(spec_n, dtype=np.float64)

                sum_spec += spec_n.astype(np.float64)
                count += 1
                pbar.update(1)

            except Exception as e:
                skipped += 1
                if args.debug:
                    print(f"[debug] Skipping {identifier}: {type(e).__name__}: {e}")
                pbar.update(1)
                continue

        pbar.close()

        if count == 0:
            raise SystemExit('No images were successfully processed.')

        avg_spec = (sum_spec / float(count)).astype(np.float32)

        os.makedirs(args.output_dir, exist_ok=True)

        tag = args.tag or ''
        tag = f'_{tag}' if tag else ''

        eps_str = _format_epsilon_for_filename(epsilon_value)

        out_npy = os.path.join(args.output_dir, f'avg_fgsm_delta_fft_eps{eps_str}{tag}.npy')
        np.save(out_npy, avg_spec)

        # Visualization
        vis = (avg_spec + 1.0) / 2.0
        out_png = os.path.join(args.output_dir, f'avg_fgsm_delta_fft_eps{eps_str}{tag}.png')
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import LogNorm

            vis_gray = np.mean(vis, axis=2)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

            ax1.imshow(np.clip(vis, 0, 1))
            ax1.set_title(f'Average FGSM delta FFT (RGB)\neps={epsilon_value:g}, mode={args.delta_mode}')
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
            plt.savefig(out_png, dpi=200, bbox_inches='tight')
            plt.close()
        except Exception:
            out_png = None

        meta = {
            'epsilon': float(epsilon_value),
            'delta_mode': args.delta_mode,
            'force_label': int(args.force_label),
            'count': int(count),
            'skipped': int(skipped),
            'linf_mean': float(np.mean(per_sample_linf)) if per_sample_linf else None,
            'linf_max': float(np.max(per_sample_linf)) if per_sample_linf else None,
            'input': {
                'folder': args.folder,
                'dataset': args.dataset,
                'split': args.split,
                'input_json': args.input_json,
                'json_hf_config': args.json_hf_config,
                'json_image_field': args.json_image_field,
                'json_no_streaming': bool(args.json_no_streaming),
                'subset': int(args.subset) if args.subset is not None else None,
                'reverse': bool(args.reverse),
            },
            'paths': {
                'finetune_path': finetune_path,
                'linear_path': linear_path,
                'out_npy': out_npy,
                'out_png': out_png,
            },
        }

        out_meta = os.path.join(args.output_dir, f'avg_fgsm_delta_fft_eps{eps_str}{tag}.json')
        with open(out_meta, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)

        print('\nSaved:')
        print(' -', out_npy)
        if out_png:
            print(' -', out_png)
        print(' -', out_meta)

        return {
            'epsilon': float(epsilon_value),
            'out_npy': out_npy,
            'out_png': out_png,
            'out_json': out_meta,
            'count': int(count),
            'skipped': int(skipped),
        }

    results = []
    for eps in eps_list:
        results.append(run_for_epsilon(float(eps)))

    if len(results) > 1:
        tag = args.tag or ''
        tag = f'_{tag}' if tag else ''
        start_s = _format_epsilon_for_filename(results[0]['epsilon'])
        end_s = _format_epsilon_for_filename(results[-1]['epsilon'])
        out_summary = os.path.join(args.output_dir, f'avg_fgsm_delta_fft_multi_eps{start_s}_to_{end_s}_steps{len(results)}{tag}.json')
        summary = {
            'epsilons': [r['epsilon'] for r in results],
            'output_dir': args.output_dir,
            'tag': args.tag,
            'runs': results,
        }
        with open(out_summary, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        print('\nMulti-epsilon summary:')
        print(' -', out_summary)
        
        # Create comparative visualization with all epsilons side by side
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import LogNorm
            
            n_eps = len(results)
            fig, axes = plt.subplots(2, n_eps, figsize=(5 * n_eps, 10))
            
            # Ensure axes is always 2D
            if n_eps == 1:
                axes = axes.reshape(2, 1)
            
            for idx, res in enumerate(results):
                eps_val = res['epsilon']
                npy_path = res['out_npy']
                
                if not os.path.exists(npy_path):
                    continue
                    
                avg_spec = np.load(npy_path)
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
            
            fig.suptitle(f'FGSM Delta FFT Comparison - {n_eps} epsilon values\n'
                        f'Mode: {args.delta_mode}, Samples: {results[0]["count"]}', 
                        fontsize=14, fontweight='bold')
            
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            out_comparison = os.path.join(args.output_dir, 
                                        f'avg_fgsm_delta_fft_comparison_eps{start_s}_to_{end_s}_steps{n_eps}{tag}.png')
            plt.savefig(out_comparison, dpi=200, bbox_inches='tight')
            plt.close()
            
            print('\nComparative visualization:')
            print(' -', out_comparison)
            
        except Exception as e:
            print(f'\nWarning: Could not create comparative visualization: {e}')
            if args.debug:
                import traceback
                traceback.print_exc()


if __name__ == '__main__':
    main()
