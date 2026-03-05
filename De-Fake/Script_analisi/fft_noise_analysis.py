import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from datasets import load_dataset
import io
import json

# NEW: make PIL tolerate some truncated JPEGs instead of crashing
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# NEW: for correct orientation based on EXIF
from PIL import ImageOps


def _safe_open_image_rgb(path: str) -> Image.Image:
    """Open an image from disk robustly and return an RGB PIL image.

    - Handles truncated/corrupt files by raising a helpful exception.
    - Applies EXIF transpose so orientation is correct.
    - Converts any mode (L/LA/P/RGBA/CMYK/…) to RGB.
    """
    try:
        # verify() reads file headers and can catch truncation early
        with Image.open(path) as im_verify:
            im_verify.verify()

        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Failed to open image '{path}': {e}")


def _apply_crop_pil(image: Image.Image, crop_size=None, crop_mode: str = "center"):
    """Optionally crop a PIL image.

    Args:
        image: PIL image
        crop_size: None, int (square), or tuple/list (h, w)
        crop_mode: 'center' or 'random'

    Returns:
        Cropped PIL image (or original if crop_size is None)
    """
    if crop_size is None:
        return image

    if isinstance(crop_size, int):
        crop_h, crop_w = crop_size, crop_size
    else:
        crop_h, crop_w = int(crop_size[0]), int(crop_size[1])

    w, h = image.size  # PIL: (W, H)
    crop_h = min(crop_h, h)
    crop_w = min(crop_w, w)

    if crop_mode not in {"center", "random"}:
        raise ValueError("crop_mode must be one of: center, random")

    if crop_mode == "center":
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
    else:
        # random crop
        if w == crop_w:
            left = 0
        else:
            left = int(np.random.randint(0, w - crop_w + 1))
        if h == crop_h:
            top = 0
        else:
            top = int(np.random.randint(0, h - crop_h + 1))

    right = left + crop_w
    bottom = top + crop_h
    return image.crop((left, top, right, bottom))


def compute_fft_spectrum(image_rgb):
    """
    Compute 2D DFT spectrum of an RGB image following the paper method:
    1. Apply 2D DFT to each RGB channel
    2. Get frequency spectrum F (discard phase information)
    3. Compute logarithmic spectrum log(F)
    4. Normalize to [-1, 1]

    Args:
        image_rgb: RGB image (numpy array with shape [H, W, 3])

    Returns:
        normalized_log_spectrum: normalized logarithmic spectrum in range [-1, 1] (shape [H, W, 3])
    """
    # Process each RGB channel separately
    normalized_channels = []

    for channel in range(3):
        # Apply 2D DFT to each channel
        f_transform = np.fft.fft2(image_rgb[:, :, channel])
        f_transform_shifted = np.fft.fftshift(f_transform)

        # Get frequency spectrum F (magnitude only, discard phase)
        magnitude_spectrum = np.abs(f_transform_shifted)

        # Compute logarithmic spectrum log(F)
        # Add small epsilon to avoid log(0)
        log_spectrum = np.log(magnitude_spectrum + 1e-10)

        # Normalize to [-1, 1]
        min_val = log_spectrum.min()
        max_val = log_spectrum.max()
        if max_val > min_val:
            normalized_spectrum = 2 * (log_spectrum - min_val) / (max_val - min_val) - 1
        else:
            normalized_spectrum = np.zeros_like(log_spectrum)

        normalized_channels.append(normalized_spectrum)

    # Stack channels back together
    normalized_log_spectrum = np.stack(normalized_channels, axis=2)

    return normalized_log_spectrum


def _match_filter(example, *, filter_field: str, filter_value):
    if filter_value is None:
        return True
    if filter_field is None:
        return True
    if filter_field not in example:
        return False
    return example.get(filter_field) == filter_value


def process_dataset_streaming(
    dataset_name,
    split='train',
    max_samples=None,
    filter_label=None,
    crop_size=None,
    crop_mode="center",
    filter_field: str = "label",
    filter_value=None,
    image_field: str = "image",
):
    """
    Process images from HuggingFace dataset in streaming mode and calculate average normalized log spectrum.
    Follows the paper method: 2D DFT -> log spectrum -> normalize to [-1, 1]

    Args:
        dataset_name: name of the HuggingFace dataset
        split: dataset split to use (train, test, validation)
        max_samples: maximum number of samples to process (None for all)
        filter_label: filter images by label (None for all, 0 for REAL, 1 for FAKE/AI-Generated)
        crop_size: None, int (square) or (h, w)
        crop_mode: 'center' or 'random'

    Returns:
        average_spectrum: average normalized log spectrum across all images (range [-1, 1])
        spectrum_list: list of spectrum arrays for each image
        image_ids: list of processed image IDs
    """
    print(f"Loading dataset '{dataset_name}' in streaming mode (split: {split})...")

    try:
        # Load dataset in streaming mode
        dataset = load_dataset(dataset_name, split=split, streaming=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None, [], []

    spectrum_list = []
    image_ids = []
    processed_count = 0

    # Create progress bar
    pbar = tqdm(desc="Processing images", total=max_samples)

    for idx, example in enumerate(dataset):
        if max_samples is not None and processed_count >= max_samples:
            break

        try:
            # Filter by label/field if specified
            if filter_label is not None and filter_value is None:
                # Backward compatible behavior
                filter_value = filter_label
            if filter_value is not None:
                if not _match_filter(example, filter_field=filter_field, filter_value=filter_value):
                    continue

            # Get image from example (dataset format may vary)
            if image_field in example and example[image_field] is not None:
                image = example[image_field]
            elif 'image' in example and example['image'] is not None:
                image = example['image']
            elif 'img' in example and example['img'] is not None:
                image = example['img']
            elif 'png' in example and example['png'] is not None:
                image = example['png']
            elif 'jpg' in example and example['jpg'] is not None:
                image = example['jpg']
            else:
                # Try to find any PIL Image in the example
                image = None
                for key, value in example.items():
                    if isinstance(value, Image.Image):
                        image = value
                        break
                if image is None:
                    print(f"Warning: No image found in example {idx}")
                    continue

            # Convert to RGB if needed
            if not isinstance(image, Image.Image):
                image = _load_image_any(image)

            image = image.convert('RGB')
            image = _apply_crop_pil(image, crop_size=crop_size, crop_mode=crop_mode)

            # Convert to RGB numpy array
            image_rgb = np.array(image).astype(np.float32)

            # Compute normalized log spectrum (2D DFT -> log -> normalize to [-1, 1])
            spectrum = compute_fft_spectrum(image_rgb)

            spectrum_list.append(spectrum)

            # Get image ID if available
            image_id = example.get('id', example.get('image_id', f'img_{idx}'))
            image_ids.append(str(image_id))

            processed_count += 1
            pbar.update(1)

        except Exception as e:
            print(f"Error processing example {idx}: {e}")
            continue

    pbar.close()

    if not spectrum_list:
        print("No images were successfully processed")
        return None, [], []

    # Calculate average spectrum
    spectrum_array = np.array(spectrum_list)
    average_spectrum = np.mean(spectrum_array, axis=0)


    print(f"Successfully processed {len(spectrum_list)} images")
    print(f"Average spectrum shape: {average_spectrum.shape}")
    print(f"Average spectrum mean: {np.mean(average_spectrum):.4f}")
    print(f"Average spectrum std: {np.std(average_spectrum):.4f}")

    return average_spectrum, spectrum_list, image_ids


def process_dataset_non_streaming(
    dataset_name,
    split='train',
    max_samples=None,
    filter_label=None,
    crop_size=None,
    crop_mode="center",
    filter_field: str = "label",
    filter_value=None,
    image_field: str = "image",
):
    """Process images from a HuggingFace dataset (non-streaming) and compute average normalized log spectrum.

    This mode downloads the split locally (may take time/disk).

    Args:
        dataset_name: HF dataset name
        split: split to use
        max_samples: maximum number of processed samples (None = all)
        filter_label: optional label filter (expects column 'label')
        crop_size: None, int (square) or (h, w)
        crop_mode: 'center' or 'random'

    Returns:
        average_spectrum, spectrum_list, image_ids
    """
    print(f"Loading dataset '{dataset_name}' (non-streaming) (split: {split})...")

    try:
        dataset = load_dataset(dataset_name, split=split, streaming=False)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None, [], []

    # Optional label filter
    if filter_label is not None and filter_value is None:
        filter_value = filter_label
    if filter_value is not None:
        if filter_field in dataset.column_names:
            dataset = dataset.filter(lambda ex: ex.get(filter_field) == filter_value)
        else:
            print(f"Warning: dataset has no '{filter_field}' column; ignoring filter")

    if len(dataset) == 0:
        print("No samples to process after filtering")
        return None, [], []

    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    spectrum_list = []
    image_ids = []

    pbar = tqdm(total=len(dataset), desc="Processing images")
    for idx, example in enumerate(dataset):
        try:
            # Get image from example (dataset format may vary)
            if image_field in example and example[image_field] is not None:
                image = example[image_field]
            elif 'image' in example and example['image'] is not None:
                image = example['image']
            elif 'img' in example and example['img'] is not None:
                image = example['img']
            elif 'png' in example and example['png'] is not None:
                image = example['png']
            elif 'jpg' in example and example['jpg'] is not None:
                image = example['jpg']
            else:
                image = None
                for _, value in example.items():
                    if isinstance(value, Image.Image):
                        image = value
                        break
                if image is None:
                    print(f"Warning: No image found in example {idx}")
                    pbar.update(1)
                    continue

            if not isinstance(image, Image.Image):
                image = _load_image_any(image)

            image = image.convert('RGB')
            image = _apply_crop_pil(image, crop_size=crop_size, crop_mode=crop_mode)

            image_rgb = np.array(image).astype(np.float32)
            spectrum = compute_fft_spectrum(image_rgb)

            spectrum_list.append(spectrum)
            image_id = example.get('id', example.get('image_id', f'img_{idx}'))
            image_ids.append(str(image_id))

        except Exception as e:
            print(f"Error processing example {idx}: {e}")
        finally:
            pbar.update(1)

    pbar.close()

    if not spectrum_list:
        print("No images were successfully processed")
        return None, [], []

    # Calculate average spectrum
    spectrum_array = np.array(spectrum_list)
    average_spectrum = np.mean(spectrum_array, axis=0)


    print(f"Successfully processed {len(spectrum_list)} images")
    print(f"Average spectrum shape: {average_spectrum.shape}")
    print(f"Average spectrum mean: {np.mean(average_spectrum):.4f}")
    print(f"Average spectrum std: {np.std(average_spectrum):.4f}")

    return average_spectrum, spectrum_list, image_ids


def process_image_folder(folder_path, max_samples=None, reverse=False, crop_size=None, crop_mode="center"):
    """
    Process all images in a folder and calculate average normalized log spectrum.
    Follows the paper method: 2D DFT -> log spectrum -> normalize to [-1, 1]

    Args:
        folder_path: path to folder containing images
        max_samples: maximum number of samples to process (None for all)
        reverse: if True, take last max_samples images; if False, take first max_samples
        crop_size: None, int (square) or (h, w)
        crop_mode: 'center' or 'random'

    Returns:
        average_spectrum: average normalized log spectrum across all images (range [-1, 1])
        spectrum_list: list of spectrum arrays for each image
        filenames: list of processed filenames
    """
    # Get all image files
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

    try:
        entries = os.listdir(folder_path)
    except Exception as e:
        print(f"Error listing folder '{folder_path}': {e}")
        return None, [], []

    image_files = [
        f for f in entries
        if os.path.isfile(os.path.join(folder_path, f))
        and os.path.splitext(f)[1].lower() in valid_extensions
    ]

    if not image_files:
        print(f"No images found in {folder_path}")
        return None, [], []

    # Sort files for consistent ordering
    image_files.sort()

    # Limit to max_samples if specified
    total_found = len(image_files)
    if max_samples is not None and len(image_files) > max_samples:
        if reverse:
            image_files = image_files[-max_samples:]
            print(f"Processing last {max_samples} out of {total_found} images")
        else:
            image_files = image_files[:max_samples]
            print(f"Processing first {max_samples} out of {total_found} images")
    else:
        print(f"Found {len(image_files)} images in {folder_path}")

    spectrum_list = []
    filenames = []

    skipped_empty = 0
    skipped_open_error = 0
    skipped_other_error = 0

    for filename in tqdm(image_files, desc="Processing images"):
        img_path = os.path.join(folder_path, filename)
        try:
            # Skip empty files early (common in some datasets)
            try:
                if os.path.getsize(img_path) == 0:
                    skipped_empty += 1
                    continue
            except OSError:
                # If we can't stat the file, let image open handle it
                pass

            # Load image safely
            image = _safe_open_image_rgb(img_path)
            image = _apply_crop_pil(image, crop_size=crop_size, crop_mode=crop_mode)

            # Convert to RGB numpy array
            image_rgb = np.array(image).astype(np.float32)
            if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
                raise ValueError(f"Unexpected image array shape: {image_rgb.shape}")

            # Compute normalized log spectrum (2D DFT -> log -> normalize to [-1, 1])
            spectrum = compute_fft_spectrum(image_rgb)

            spectrum_list.append(spectrum)
            filenames.append(filename)

        except RuntimeError as e:
            skipped_open_error += 1
            print(f"Skipping '{filename}': {e}")
            continue
        except Exception as e:
            skipped_other_error += 1
            print(f"Error processing {filename}: {e}")
            continue

    total_attempted = len(image_files)
    total_processed = len(spectrum_list)
    total_skipped = total_attempted - total_processed

    print(
        f"Folder mode summary -> attempted: {total_attempted}, processed: {total_processed}, skipped: {total_skipped} "
        f"(empty: {skipped_empty}, open errors: {skipped_open_error}, other: {skipped_other_error})"
    )

    if not spectrum_list:
        print("No images were successfully processed")
        return None, [], []

    # Calculate average spectrum
    spectrum_array = np.array(spectrum_list)
    average_spectrum = np.mean(spectrum_array, axis=0)


    print(f"Successfully processed {len(spectrum_list)} images")
    print(f"Average spectrum shape: {average_spectrum.shape}")
    print(f"Average spectrum mean: {np.mean(average_spectrum):.4f}")
    print(f"Average spectrum std: {np.std(average_spectrum):.4f}")

    return average_spectrum, spectrum_list, filenames


def process_images_from_json(
    json_path: str,
    max_samples=None,
    reverse: bool = False,
    crop_size=None,
    crop_mode: str = "center",
    base_dir: str = None,
    # NEW: HF fallback
    hf_dataset: str = None,
    hf_config: str = None,
    hf_split: str = "train",
    hf_image_field: str = "image",
    hf_no_streaming: bool = False,
):
    """Process images listed in a JSON manifest and compute average normalized log spectrum.

    Supports two ways of retrieving images:
    1) Local paths inside JSON records (record["image"]["path"]) if they exist.
    2) If paths are missing/not found, optionally re-load the HuggingFace dataset and use
       record["index"] to fetch the sample, then read the image from `hf_image_field`.

    Args:
        json_path: path to JSON file
        max_samples: max number of records to process
        reverse: if True, take last max_samples records
        crop_size/crop_mode: optional crop
        base_dir: relative image paths are resolved against this directory.
        hf_dataset/hf_config/hf_split: if provided, enable HF fallback fetching.
        hf_image_field: dataset image column to use.
        hf_no_streaming: if True load dataset non-streaming (downloaded). Otherwise streaming.

    Returns:
        average_spectrum, spectrum_list, identifiers
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(json_path))

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("JSON must contain a list under key 'records'")

    if not records:
        print("No records found in JSON")
        return None, [], []

    # Apply max_samples + reverse
    total_in_json = len(records)
    if max_samples is not None and len(records) > max_samples:
        if reverse:
            records = records[-max_samples:]
            print(f"Processing last {max_samples} out of {total_in_json} JSON records")
        else:
            records = records[:max_samples]
            print(f"Processing first {max_samples} out of {total_in_json} JSON records")
    else:
        print(f"Found {len(records)} records in JSON")

    # Prepare HF dataset fallback (optional)
    hf_ds = None
    if hf_dataset is not None:
        try:
            print(
                f"Loading HF dataset for JSON fallback: {hf_dataset}"
                + (f" (config={hf_config})" if hf_config else "")
                + f", split={hf_split}, mode={'non-streaming' if hf_no_streaming else 'streaming'}"
            )
            hf_ds = load_dataset(
                hf_dataset,
                hf_config,
                split=hf_split,
                streaming=not hf_no_streaming,
            )
        except Exception as e:
            print(f"Warning: couldn't load HF dataset fallback: {e}")
            hf_ds = None

    spectrum_list = []
    identifiers = []
    skipped_no_path = 0
    skipped_not_found = 0
    used_hf_fallback = 0

    for rec in tqdm(records, desc="Processing images"):
        try:
            img_path = None
            if isinstance(rec, dict):
                img_obj = rec.get("image", {})
                if isinstance(img_obj, dict):
                    img_path = img_obj.get("path")

                if not img_path:
                    for k in ("path", "image_path", "file", "filename"):
                        if rec.get(k):
                            img_path = rec[k]
                            break

            image = None

            # 1) Try local path
            if img_path:
                if not os.path.isabs(img_path):
                    img_path_abs = os.path.join(base_dir, img_path)
                else:
                    img_path_abs = img_path

                if os.path.exists(img_path_abs):
                    image = Image.open(img_path_abs).convert("RGB")
                elif os.path.exists(img_path):
                    image = Image.open(img_path).convert("RGB")
                else:
                    skipped_not_found += 1

            else:
                skipped_no_path += 1

            # 2) HF fallback using index
            if image is None and hf_ds is not None and isinstance(rec, dict) and "index" in rec:
                idx = rec.get("index")
                if idx is None:
                    pass
                else:
                    try:
                        idx = int(idx)
                        if hf_no_streaming:
                            ex = hf_ds[idx]
                        else:
                            # streaming: iterate until idx (slow but works for small idx/max_samples)
                            # If you need random access in streaming, prefer --no_streaming.
                            ex = None
                            for i, e in enumerate(hf_ds):
                                if i == idx:
                                    ex = e
                                    break
                            if ex is None:
                                raise IndexError(idx)

                        # If the requested field doesn't exist (common for dragon: uses 'png'), auto-pick.
                        field = hf_image_field
                        if field not in ex or ex.get(field) is None:
                            field = _pick_first_existing_field(ex, [hf_image_field, "png", "jpg", "image", "img"])

                        v = ex.get(field)
                        img = _load_image_any(v)
                        image = img.convert("RGB")
                        used_hf_fallback += 1
                    except Exception as e:
                        print(f"HF fallback failed for index={idx}: {e}")
                        image = None

            if image is None:
                continue

            image = _apply_crop_pil(image, crop_size=crop_size, crop_mode=crop_mode)
            image_rgb = np.array(image).astype(np.float32)
            spectrum = compute_fft_spectrum(image_rgb)

            spectrum_list.append(spectrum)

            if isinstance(rec, dict):
                identifiers.append(str(rec.get("index", "unknown")))
            else:
                identifiers.append("unknown")

        except Exception as e:
            print(f"Error processing JSON record: {e}")
            continue

    if not spectrum_list:
        print(
            "No images were successfully processed from JSON. "
            "If your JSON comes from HuggingFace streaming, it likely doesn't contain local paths. "
            "Try providing HF fallback args: --json_hf_dataset ... (and ideally --json_hf_no_streaming)."
        )
        return None, [], []

    spectrum_array = np.array(spectrum_list)
    average_spectrum = np.mean(spectrum_array, axis=0)

    print(f"Successfully processed {len(spectrum_list)} images from JSON")
    print(f"Used HF fallback for: {used_hf_fallback} images")
    print(f"Skipped records w/o path: {skipped_no_path}")
    print(f"Skipped records path not found: {skipped_not_found}")
    print(f"Average spectrum shape: {average_spectrum.shape}")
    print(f"Average spectrum mean: {np.mean(average_spectrum):.4f}")
    print(f"Average spectrum std: {np.std(average_spectrum):.4f}")

    return average_spectrum, spectrum_list, identifiers


def save_results(average_spectrum, output_dir, folder_name):
    """
    Save the average normalized log spectrum results.
    Spectrum is normalized to [-1, 1] following the paper method.

    Args:
        average_spectrum: average normalized log spectrum array (range [-1, 1], shape [H, W, 3] for RGB)
        output_dir: directory to save results
        folder_name: name of the processed folder (for naming outputs)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save as numpy array
    np.save(os.path.join(output_dir, f'average_spectrum_{folder_name}.npy'), average_spectrum)
    print(f"Saved average spectrum array to: {output_dir}/average_spectrum_{folder_name}.npy")

    # Save visualization
    fig = plt.figure(figsize=(18, 10))

    # RGB composite spectrum (normalized to [0, 1] for visualization)
    plt.subplot(2, 3, 1)
    # Convert from [-1, 1] to [0, 1] for visualization
    spectrum_vis = (average_spectrum + 1) / 2
    plt.imshow(spectrum_vis)
    plt.title(f'RGB Normalized Log Spectrum - {folder_name}')
    plt.axis('off')

    # Individual channels
    channel_names = ['Red', 'Green', 'Blue']
    channel_colors = ['Reds', 'Greens', 'Blues']

    for i, (name, cmap) in enumerate(zip(channel_names, channel_colors)):
        plt.subplot(2, 3, i + 2)
        plt.imshow(average_spectrum[:, :, i], cmap=cmap, vmin=-1, vmax=1)
        plt.title(f'{name} Channel (Normalized [-1, 1])')
        plt.colorbar(label='Normalized Log Magnitude')
        plt.axis('off')

    # Histogram of spectrum values (all channels)
    plt.subplot(2, 3, 5)
    for i, (name, color) in enumerate(zip(channel_names, ['red', 'green', 'blue'])):
        plt.hist(average_spectrum[:, :, i].flatten(), bins=100, alpha=0.5, label=name, color=color)
    plt.title('Normalized Log Spectrum Distribution (All Channels)')
    plt.xlabel('Normalized Log Magnitude')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axvline(x=-1, color='k', linestyle='--', alpha=0.3)
    plt.axvline(x=1, color='k', linestyle='--', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)

    # Average across all channels
    plt.subplot(2, 3, 6)
    average_all_channels = np.mean(average_spectrum, axis=2)
    plt.imshow(average_all_channels, cmap='viridis', vmin=-1, vmax=1)
    plt.title('Average of All Channels (Normalized [-1, 1])')
    plt.colorbar(label='Normalized Log Magnitude')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'average_spectrum_{folder_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to: {output_dir}/average_spectrum_{folder_name}.png")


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

    # Sometimes datasets returns an object with .get('bytes') etc but not a dict.
    # Last resort: try to convert to bytes if it quacks like it.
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


def main():
    parser = argparse.ArgumentParser(description='Compute normalized log spectrum from images (2D DFT -> log -> normalize to [-1, 1])')
    parser.add_argument('--input_folder', type=str, default=None,
                        help='Path to folder containing images (optional, use --dataset for streaming)')
    parser.add_argument(
        '--input_json',
        type=str,
        default=None,
        help='Path to a JSON manifest containing image paths (e.g., created by export_dragon_by_model.py).',
    )
    parser.add_argument(
        '--json_hf_dataset',
        type=str,
        default=None,
        help='(JSON mode) If JSON does not contain local image paths, load this HF dataset and fetch samples by record index.',
    )
    parser.add_argument(
        '--json_hf_config',
        type=str,
        default=None,
        help='(JSON mode) HF dataset config/subset name (e.g., Regular).',
    )
    parser.add_argument(
        '--json_hf_split',
        type=str,
        default='train',
        help='(JSON mode) HF split used for fallback (default: train).',
    )
    parser.add_argument(
        '--json_hf_image_field',
        type=str,
        default='image',
        help='(JSON mode) Image field name in HF dataset (default: image).',
    )
    parser.add_argument(
        '--json_hf_no_streaming',
        action='store_true',
        help='(JSON mode) Use non-streaming HF mode (recommended for random access by index).',
    )
    parser.add_argument('--dataset', type=str, default='jimizzni/uvit-generated-coco',
                        help='HuggingFace dataset name for dataset mode (default: jimizzni/uvit-generated-coco)')
    parser.add_argument('--split', type=str, default='train',
                        help='Dataset split to use (default: train)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to process (default: None for all)')
    parser.add_argument('--reverse', '-r', action='store_true',
                        help='Take last max_samples images instead of first (only for --input_folder mode)')
    parser.add_argument('--filter_label', type=int, default=None, choices=[0, 1],
                        help='Filter images by label: 0 for REAL, 1 for FAKE/AI-Generated (default: None for all)')
    parser.add_argument('--output_dir', type=str, default='fft_results',
                        help='Directory to save results (default: fft_results)')

    parser.add_argument(
        '--no_streaming',
        action='store_true',
        help='Use HuggingFace non-streaming mode (download dataset locally). Default uses streaming for --dataset mode.',
    )

    parser.add_argument('--crop_size', type=int, nargs='*', default=None,
                        help='Optional crop size: provide 1 int for square crop (e.g. --crop_size 224) or 2 ints for (H W) (e.g. --crop_size 224 224).')
    parser.add_argument('--crop_mode', type=str, default='center', choices=['center', 'random'],
                        help='Crop mode when --crop_size is set (default: center).')

    parser.add_argument(
        '--filter_field',
        type=str,
        default='label',
        help="Which dataset field to use for filtering (default: 'label').",
    )
    parser.add_argument(
        '--filter_value',
        type=str,
        default=None,
        help="Value to match for --filter_field. Use this for datasets where labels aren't 0/1. "
             "(Example: --filter_field source --filter_value real)",
    )
    parser.add_argument(
        '--image_field',
        type=str,
        default='image',
        help="Which dataset field contains the image. Useful for datasets with multiple image columns (e.g. 'FLUX.1-dev').",
    )
    parser.add_argument(
        '--all_image_fields',
        action='store_true',
        help='If set (dataset mode only), process all fields that contain PIL images (one run per field) and save separate outputs.',
    )

    args = parser.parse_args()

    crop_size = None
    if args.crop_size is not None and len(args.crop_size) > 0:
        if len(args.crop_size) == 1:
            crop_size = int(args.crop_size[0])
        elif len(args.crop_size) == 2:
            crop_size = (int(args.crop_size[0]), int(args.crop_size[1]))
        else:
            raise ValueError("--crop_size expects 1 value (square) or 2 values (H W)")

    # If user passed --filter_label, keep old semantics; if --filter_value is set we try to parse to int/float if possible.
    parsed_filter_value = args.filter_value
    if parsed_filter_value is not None:
        # Try int then float, else keep string
        try:
            parsed_filter_value = int(parsed_filter_value)
        except Exception:
            try:
                parsed_filter_value = float(parsed_filter_value)
            except Exception:
                pass

    # Determine processing mode
    if args.input_folder is not None:
        # Local folder mode
        if not os.path.exists(args.input_folder):
            print(f"Error: Input folder '{args.input_folder}' does not exist")
            return

        folder_name = os.path.basename(os.path.normpath(args.input_folder))

        print(f"\nProcessing images from local folder: {args.input_folder}")
        print(f"Max samples: {args.max_samples if args.max_samples else 'All'}")
        print(f"Order: {'Last images' if args.reverse else 'First images'}")

        average_spectrum, spectrum_list, filenames = process_image_folder(
            args.input_folder,
            max_samples=args.max_samples,
            reverse=args.reverse,
            crop_size=crop_size,
            crop_mode=args.crop_mode,
        )
    elif args.input_json is not None:
        if not os.path.exists(args.input_json):
            print(f"Error: Input JSON '{args.input_json}' does not exist")
            return

        folder_name = os.path.splitext(os.path.basename(args.input_json))[0]
        print(f"\nProcessing images from JSON manifest: {args.input_json}")
        print(f"Max samples: {args.max_samples if args.max_samples else 'All'}")
        print(f"Order: {'Last records' if args.reverse else 'First records'}")

        average_spectrum, spectrum_list, filenames = process_images_from_json(
            args.input_json,
            max_samples=args.max_samples,
            reverse=args.reverse,
            crop_size=crop_size,
            crop_mode=args.crop_mode,
            hf_dataset=args.json_hf_dataset,
            hf_config=args.json_hf_config,
            hf_split=args.json_hf_split,
            hf_image_field=args.json_hf_image_field,
            hf_no_streaming=args.json_hf_no_streaming,
        )
    else:
        folder_name = args.dataset.replace('/', '_') + f'_{args.split}'

        print(f"\nProcessing images from HuggingFace dataset: {args.dataset}")
        print(f"Split: {args.split}")
        print(f"Max samples: {args.max_samples if args.max_samples else 'All'}")
        print(f"Filter label: {args.filter_label if args.filter_label is not None else 'None (all labels)'}")
        print(f"Mode: {'non-streaming (downloaded)' if args.no_streaming else 'streaming'}")

        def _process_one_field(one_image_field: str):
            one_folder_name = f"{folder_name}__{one_image_field.replace('/', '_')}"
            print(f"\nUsing image field: {one_image_field}")
            if args.no_streaming:
                return process_dataset_non_streaming(
                    args.dataset,
                    split=args.split,
                    max_samples=args.max_samples,
                    filter_label=args.filter_label,
                    crop_size=crop_size,
                    crop_mode=args.crop_mode,
                    filter_field=args.filter_field,
                    filter_value=parsed_filter_value,
                    image_field=one_image_field,
                ), one_folder_name
            return process_dataset_streaming(
                args.dataset,
                split=args.split,
                max_samples=args.max_samples,
                filter_label=args.filter_label,
                crop_size=crop_size,
                crop_mode=args.crop_mode,
                filter_field=args.filter_field,
                filter_value=parsed_filter_value,
                image_field=one_image_field,
            ), one_folder_name

        if args.all_image_fields:
            # Discover image-like fields from the first example
            ds_tmp = load_dataset(args.dataset, split=args.split, streaming=True)
            first = next(iter(ds_tmp))
            candidate_fields = [k for k, v in first.items() if isinstance(v, Image.Image)]
            if not candidate_fields:
                print("Error: --all_image_fields set but no PIL image fields found in the first example.")
                return

            print(f"Discovered image fields: {candidate_fields}")

            combined_sum = None
            combined_count = 0
            combined_shape = None

            for f in candidate_fields:
                (average_spectrum, spectrum_list, filenames), out_name = _process_one_field(f)
                if average_spectrum is not None:
                    save_results(average_spectrum, args.output_dir, out_name)

                    # Accumulate combined
                    if combined_sum is None:
                        combined_shape = average_spectrum.shape
                        combined_sum = np.zeros_like(average_spectrum, dtype=np.float64)
                    if average_spectrum.shape != combined_shape:
                        print(
                            f"Warning: skipping '{f}' for combined result because shape differs "
                            f"({average_spectrum.shape} vs {combined_shape})."
                        )
                    else:
                        combined_sum += average_spectrum.astype(np.float64)
                        combined_count += 1
                else:
                    print(f"Processing failed for image field: {f}")

            if combined_count > 0:
                combined_avg = (combined_sum / float(combined_count)).astype(np.float32)
                combined_name = f"{folder_name}__combined_{combined_count}_fields"
                print(f"\nSaving combined result computed from {combined_count} image fields -> {combined_name}")
                save_results(combined_avg, args.output_dir, combined_name)
            else:
                print("Warning: no fields contributed to the combined result.")

            print("\nProcessing complete!")
            return

        # Single image field mode
        if args.no_streaming:
            average_spectrum, spectrum_list, filenames = process_dataset_non_streaming(
                args.dataset,
                split=args.split,
                max_samples=args.max_samples,
                filter_label=args.filter_label,
                crop_size=crop_size,
                crop_mode=args.crop_mode,
                filter_field=args.filter_field,
                filter_value=parsed_filter_value,
                image_field=args.image_field,
            )
        else:
            average_spectrum, spectrum_list, filenames = process_dataset_streaming(
                args.dataset,
                split=args.split,
                max_samples=args.max_samples,
                filter_label=args.filter_label,
                crop_size=crop_size,
                crop_mode=args.crop_mode,
                filter_field=args.filter_field,
                filter_value=parsed_filter_value,
                image_field=args.image_field,
            )

    if average_spectrum is not None:
        # Save results
        save_results(average_spectrum, args.output_dir, folder_name)
        print(f"\nProcessing complete!")
    else:
        print("\nProcessing failed!")


if __name__ == "__main__":
    main()
