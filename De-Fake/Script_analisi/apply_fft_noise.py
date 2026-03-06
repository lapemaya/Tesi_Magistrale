#!/usr/bin/env python3
"""
Apply FFT noise from a .npy file to an image.

This script:
1. Loads an FFT spectrum from a .npy file (e.g., from fgsm_perturbation_fft_average.py)
2. Loads an input image
3. Converts the image to frequency domain (FFT)
4. Adds the stored noise spectrum
5. Converts back to spatial domain (inverse FFT)
6. Saves the result

The .npy file should contain a [H,W,3] float array representing the FFT spectrum.
"""

import os
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def load_fft_noise(npy_path: str) -> np.ndarray:
    """Load FFT noise spectrum from .npy file.
    
    Args:
        npy_path: Path to .npy file containing FFT spectrum [H,W,3]
        
    Returns:
        FFT spectrum array [H,W,3]
    """
    spectrum = np.load(npy_path)
    print(f"Loaded FFT noise from: {npy_path}")
    print(f"  Shape: {spectrum.shape}")
    print(f"  Range: [{spectrum.min():.4f}, {spectrum.max():.4f}]")
    return spectrum


def image_to_fft(img: np.ndarray) -> np.ndarray:
    """Convert RGB image to FFT spectrum.
    
    Args:
        img: RGB image array [H,W,3] in range [0,1]
        
    Returns:
        FFT spectrum [H,W,3] (complex)
    """
    fft_channels = []
    for c in range(3):
        f = np.fft.fft2(img[:, :, c])
        f = np.fft.fftshift(f)
        fft_channels.append(f)
    return np.stack(fft_channels, axis=2)


def fft_to_image(fft_spectrum: np.ndarray) -> np.ndarray:
    """Convert FFT spectrum back to RGB image.
    
    Args:
        fft_spectrum: FFT spectrum [H,W,3] (complex)
        
    Returns:
        RGB image array [H,W,3] in range [0,1]
    """
    img_channels = []
    for c in range(3):
        f = np.fft.ifftshift(fft_spectrum[:, :, c])
        img_c = np.fft.ifft2(f)
        img_c = np.real(img_c)  # Take real part (imaginary should be ~0)
        img_channels.append(img_c)
    img = np.stack(img_channels, axis=2)
    return np.clip(img, 0, 1)


def denormalize_spectrum(normalized_spectrum: np.ndarray) -> np.ndarray:
    """Convert normalized spectrum [-1,1] back to log magnitude scale.
    
    The stored .npy files are normalized to [-1,1] for visualization.
    We need to denormalize them before applying.
    
    Args:
        normalized_spectrum: Normalized spectrum [-1,1]
        
    Returns:
        Log magnitude spectrum
    """
    # Reverse the normalization: x_norm = (x - min) / (max - min) * 2 - 1
    # So: x = ((x_norm + 1) / 2) * (max - min) + min
    # But we don't know original min/max, so we'll treat it as relative scaling
    return normalized_spectrum


def apply_fft_noise(
    img: np.ndarray,
    noise_spectrum: np.ndarray,
    scale: float = 1.0,
    mode: str = 'additive'
) -> np.ndarray:
    """Apply FFT noise to an image.
    
    Args:
        img: Input image [H,W,3] in range [0,1]
        noise_spectrum: FFT noise spectrum [H,W,3] (log magnitude, normalized)
        scale: Scaling factor for the noise (default: 1.0)
        mode: How to apply noise - 'additive' or 'multiplicative'
        
    Returns:
        Perturbed image [H,W,3] in range [0,1]
    """
    # Convert image to FFT
    img_fft = image_to_fft(img)
    
    # Denormalize the noise spectrum (it's stored as normalized log magnitude)
    noise_log_mag = denormalize_spectrum(noise_spectrum)
    
    # Convert log magnitude to magnitude: mag = exp(log_mag)
    noise_mag = np.exp(noise_log_mag)
    
    # The stored noise is magnitude only, but FFT is complex
    # We need to create a complex perturbation
    # Strategy: modulate the magnitude of the image FFT by the noise magnitude
    
    for c in range(3):
        img_mag = np.abs(img_fft[:, :, c])
        img_phase = np.angle(img_fft[:, :, c])
        
        if mode == 'additive':
            # Add noise magnitude to image magnitude
            new_mag = img_mag + scale * noise_mag[:, :, c]
        elif mode == 'multiplicative':
            # Multiply image magnitude by (1 + scale * noise)
            new_mag = img_mag * (1.0 + scale * noise_mag[:, :, c] / np.max(noise_mag[:, :, c]))
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Reconstruct complex FFT with new magnitude and original phase
        img_fft[:, :, c] = new_mag * np.exp(1j * img_phase)
    
    # Convert back to spatial domain
    perturbed_img = fft_to_image(img_fft)
    
    return perturbed_img


def main():
    parser = argparse.ArgumentParser(
        description='Apply FFT noise from .npy file to an image'
    )
    
    parser.add_argument('--input_image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--noise_npy', type=str, required=True,
                        help='Path to .npy file containing FFT noise spectrum')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save output image (default: input_noisy.png)')
    parser.add_argument('--scale', type=float, default=0.01,
                        help='Noise scaling factor (default: 0.01)')
    parser.add_argument('--mode', type=str, default='additive', choices=['additive', 'multiplicative'],
                        help='How to apply noise: additive or multiplicative (default: additive)')
    parser.add_argument('--visualize', action='store_true',
                        help='Create a comparison visualization')
    parser.add_argument('--resize', type=int, default=None,
                        help='Resize image to this size (square) before processing')
    
    args = parser.parse_args()
    
    # Check inputs
    if not os.path.exists(args.input_image):
        raise FileNotFoundError(f"Input image not found: {args.input_image}")
    if not os.path.exists(args.noise_npy):
        raise FileNotFoundError(f"Noise .npy file not found: {args.noise_npy}")
    
    # Load noise spectrum
    noise_spectrum = load_fft_noise(args.noise_npy)
    
    # Load input image
    print(f"\nLoading image: {args.input_image}")
    img_pil = Image.open(args.input_image).convert('RGB')
    
    # Resize if requested
    if args.resize is not None:
        print(f"Resizing image to {args.resize}x{args.resize}")
        img_pil = img_pil.resize((args.resize, args.resize), Image.BICUBIC)
    
    # Ensure image matches noise spectrum size
    noise_h, noise_w = noise_spectrum.shape[:2]
    if img_pil.size != (noise_w, noise_h):
        print(f"Resizing image from {img_pil.size} to match noise spectrum {(noise_w, noise_h)}")
        img_pil = img_pil.resize((noise_w, noise_h), Image.BICUBIC)
    
    # Convert to numpy array [0,1]
    img = np.array(img_pil).astype(np.float32) / 255.0
    print(f"  Image shape: {img.shape}")
    print(f"  Image range: [{img.min():.4f}, {img.max():.4f}]")
    
    # Apply noise
    print(f"\nApplying FFT noise (scale={args.scale}, mode={args.mode})...")
    perturbed_img = apply_fft_noise(img, noise_spectrum, scale=args.scale, mode=args.mode)
    
    # Calculate difference
    diff = np.abs(perturbed_img - img)
    print(f"  Perturbation L∞: {diff.max():.6f}")
    print(f"  Perturbation mean: {diff.mean():.6f}")
    
    # Save output
    if args.output is None:
        base, ext = os.path.splitext(args.input_image)
        args.output = f"{base}_noisy{ext}"
    
    perturbed_pil = Image.fromarray((perturbed_img * 255).astype(np.uint8))
    perturbed_pil.save(args.output)
    print(f"\nSaved perturbed image to: {args.output}")
    
    # Visualization
    if args.visualize:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(perturbed_img)
        axes[1].set_title(f'With FFT Noise (scale={args.scale})')
        axes[1].axis('off')
        
        # Show difference (amplified for visibility)
        diff_vis = np.clip(diff * 10, 0, 1)
        axes[2].imshow(diff_vis)
        axes[2].set_title(f'Difference (×10)\nL∞={diff.max():.6f}')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        vis_path = args.output.replace('.png', '_comparison.png').replace('.jpg', '_comparison.png')
        plt.savefig(vis_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved comparison visualization to: {vis_path}")


if __name__ == '__main__':
    main()
