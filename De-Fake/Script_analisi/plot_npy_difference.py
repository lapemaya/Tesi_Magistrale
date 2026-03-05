import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def plot_difference(file1, file2, output_file=None):
    """
    Load two .npy files, compute their difference, and plot it.

    Args:
        file1: path to first .npy file
        file2: path to second .npy file
        output_file: optional path to save the plot
    """
    # Load the numpy arrays
    print(f"Loading {file1}...")
    array1 = np.load(file1)
    print(f"  Shape: {array1.shape}, Mean: {np.mean(array1):.4f}, Std: {np.std(array1):.4f}")

    print(f"Loading {file2}...")
    array2 = np.load(file2)
    print(f"  Shape: {array2.shape}, Mean: {np.mean(array2):.4f}, Std: {np.std(array2):.4f}")

    # Check if shapes match
    if array1.shape != array2.shape:
        print(f"ERROR: Shape mismatch! {array1.shape} vs {array2.shape}")
        return

    # Compute difference
    difference = array1 - array2
    print(f"\nDifference statistics:")
    print(f"  Mean: {np.mean(difference):.4f}")
    print(f"  Std: {np.std(difference):.4f}")
    print(f"  Min: {np.min(difference):.4f}")
    print(f"  Max: {np.max(difference):.4f}")

    # Determine if RGB or grayscale
    is_rgb = len(difference.shape) == 3 and difference.shape[2] == 3

    # Fixed scale for absolute-difference plots
    abs_vmin, abs_vmax = 0.0, 0.14

    # Create visualization
    if is_rgb:
        # RGB image - show composite and individual channels
        fig = plt.figure(figsize=(20, 12))

        # File 1
        plt.subplot(3, 4, 1)
        plt.imshow((array1 + 1) / 2 if array1.min() < 0 else array1 / array1.max())
        plt.title(f'File 1: {os.path.basename(file1)}')
        plt.axis('off')

        # File 2
        plt.subplot(3, 4, 2)
        plt.imshow((array2 + 1) / 2 if array2.min() < 0 else array2 / array2.max())
        plt.title(f'File 2: {os.path.basename(file2)}')
        plt.axis('off')

        # Difference RGB composite
        plt.subplot(3, 4, 3)
        diff_normalized = (difference - difference.min()) / (difference.max() - difference.min())
        plt.imshow(diff_normalized)
        plt.title('Difference (RGB Composite)')
        plt.axis('off')

        # Difference heatmap (average of channels)
        plt.subplot(3, 4, 4)
        diff_avg = np.mean(np.abs(difference), axis=2)
        im = plt.imshow(diff_avg, cmap='hot', vmin=abs_vmin, vmax=abs_vmax)
        plt.title('Abs Difference (Average)')
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.axis('off')

        # Individual channels
        channel_names = ['Red', 'Green', 'Blue']
        channel_colors = ['Reds', 'Greens', 'Blues']

        for i, (name, cmap) in enumerate(zip(channel_names, channel_colors)):
            # File 1 channel
            plt.subplot(3, 4, 5 + i)
            plt.imshow(array1[:, :, i], cmap=cmap)
            plt.title(f'File 1 - {name}')
            plt.axis('off')

            # File 2 channel
            plt.subplot(3, 4, 9 + i)
            plt.imshow(array2[:, :, i], cmap=cmap)
            plt.title(f'File 2 - {name}')
            plt.axis('off')

        # Difference for each channel (positions 8, 11, 12)
        diff_positions = [8, 11, 12]
        for i, (name, cmap) in enumerate(zip(channel_names, channel_colors)):
            plt.subplot(3, 4, diff_positions[i])
            im = plt.imshow(difference[:, :, i], cmap='RdBu_r', vmin=-np.abs(difference).max(), vmax=np.abs(difference).max())
            plt.title(f'Difference - {name}')
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.axis('off')

        # Histogram of differences (positions 9, 10)
        plt.subplot(3, 4, 9)
        plt.axis('off')  # Empty space

        plt.subplot(3, 4, 10)
        for i, (name, color) in enumerate(zip(channel_names, ['red', 'green', 'blue'])):
            plt.hist(difference[:, :, i].flatten(), bins=100, alpha=0.5, label=name, color=color)
        plt.title('Difference Distribution (All Channels)')
        plt.xlabel('Difference Value')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)

    else:
        # Grayscale or 2D array
        fig = plt.figure(figsize=(16, 10))

        # File 1
        plt.subplot(2, 3, 1)
        im1 = plt.imshow(array1, cmap='viridis')
        plt.title(f'File 1: {os.path.basename(file1)}')
        plt.colorbar(im1, fraction=0.046, pad=0.04)
        plt.axis('off')

        # File 2
        plt.subplot(2, 3, 2)
        im2 = plt.imshow(array2, cmap='viridis')
        plt.title(f'File 2: {os.path.basename(file2)}')
        plt.colorbar(im2, fraction=0.046, pad=0.04)
        plt.axis('off')

        # Difference
        plt.subplot(2, 3, 3)
        im_diff = plt.imshow(difference, cmap='RdBu_r', vmin=-np.abs(difference).max(), vmax=np.abs(difference).max())
        plt.title('Difference (File1 - File2)')
        plt.colorbar(im_diff, fraction=0.046, pad=0.04)
        plt.axis('off')

        # Absolute difference
        plt.subplot(2, 3, 4)
        im_abs = plt.imshow(np.abs(difference), cmap='hot', vmin=abs_vmin, vmax=abs_vmax)
        plt.title('Absolute Difference')
        plt.colorbar(im_abs, fraction=0.046, pad=0.04)
        plt.axis('off')

        # Histogram of differences
        plt.subplot(2, 3, 5)
        plt.hist(difference.flatten(), bins=100, alpha=0.7, color='blue', edgecolor='black')
        plt.title('Difference Distribution')
        plt.xlabel('Difference Value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        plt.axvline(x=0, color='r', linestyle='--', linewidth=2)

        # Statistics text
        plt.subplot(2, 3, 6)
        plt.axis('off')
        stats_text = f"""
        Difference Statistics:
        
        Mean: {np.mean(difference):.6f}
        Median: {np.median(difference):.6f}
        Std Dev: {np.std(difference):.6f}
        
        Min: {np.min(difference):.6f}
        Max: {np.max(difference):.6f}
        
        Mean Abs: {np.mean(np.abs(difference)):.6f}
        
        % within ±0.01: {100 * np.sum(np.abs(difference) < 0.01) / difference.size:.2f}%
        % within ±0.1: {100 * np.sum(np.abs(difference) < 0.1) / difference.size:.2f}%
        """
        plt.text(0.1, 0.5, stats_text, fontsize=12, family='monospace', verticalalignment='center')

    plt.tight_layout()

    # Save or show
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {output_file}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Compute and plot the difference between two .npy files')
    parser.add_argument('file1', type=str, help='Path to first .npy file')
    parser.add_argument('file2', type=str, help='Path to second .npy file')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output file path for the plot (if not specified, will display)')

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.file1):
        print(f"ERROR: File not found: {args.file1}")
        return
    if not os.path.exists(args.file2):
        print(f"ERROR: File not found: {args.file2}")
        return

    # Plot difference
    plot_difference(args.file1, args.file2, args.output)


if __name__ == "__main__":
    main()
