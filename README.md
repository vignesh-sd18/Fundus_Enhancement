# Fundus Enhancement (Adaptive CLAHE + Otsu + Edge-Aware Cleanup)

This repository contains a single-script pipeline for enhancing retinal (fundus) images using an Adaptive CLAHE (Contrast Limited Adaptive Histogram Equalization) strategy combined with Otsu thresholding and an edge-aware mask cleanup step.

The main script is `fundus_enhancement.py`.

## What it does

- Loads a fundus image (BGR color expected).
- Converts to a luminance channel (HSV-V or LAB-L) and computes Otsu separability (η) to choose CLAHE parameters adaptively.
- Applies CLAHE to the luminance channel with parameters chosen based on η.
- Performs Otsu thresholding on the enhanced luminance to generate a binary mask.
- Detects edges via Sobel and computes an edge map (also thresholded with Otsu).
- Performs Edge-Aware Mask Cleanup by combining the Otsu mask and the edge map.
- Saves visualization and intermediate results to files.

## Outputs

Running the script will create the following files in the working directory:

- `enhanced.jpg` — the color image after adaptive CLAHE
- `otsu_mask.jpg` — the raw Otsu binary mask from the enhanced luminance
- `cleaned_mask.jpg` — the edge-aware cleaned mask
- `overlay.jpg` — the enhanced image with the cleaned mask shown as a green overlay

The main function also returns the NumPy arrays for these images so you can import and use the pipeline from other code.

## Requirements

- Python 3.8+ (other 3.x versions should work)
- Packages used by `fundus_enhancement.py`:
  - opencv-python
  - numpy
  - scikit-image
  - matplotlib

You can install them using pip:

```powershell
pip install opencv-python numpy scikit-image matplotlib
```

(Optional) To create a `requirements.txt` file quickly:

```powershell
pip freeze | Select-String "opencv|numpy|scikit-image|matplotlib" > requirements.txt
```

## Usage

There are two simple ways to use the code:

1) Edit the script's `image_path` variable in the `if __name__ == "__main__":` block and run the script. Example (from project root):

```powershell
python fundus_enhancement.py
```

By default the script sets `image_path = 'fundus_image.jpg'` — replace that with your image file path (absolute or relative).

2) Import the function from Python and call it directly (programmatic use):

```python
from fundus_enhancement import adaptive_clahe_otsu_eamc, display_results

original, enhanced, otsu_mask, cleaned_mask, overlay = adaptive_clahe_otsu_eamc("path/to/your_image.jpg", color_space='HSV')
display_results(original, enhanced, otsu_mask, cleaned_mask, overlay)
```

Parameter notes:
- `color_space`: either `'HSV'` (uses V channel) or `'LAB'` (uses L channel). Any other value will raise a ValueError.

## Example

After running the script on `fundus_image.jpg`, expect printed output like:

```
Separability (η): 0.523
CLAHE Parameters - Clip Limit: 2.5, Tile Size: (6, 6)
```

And the four images described in "Outputs" will be written to disk.

## Troubleshooting

- If you see `Image not found.` (`ValueError`), ensure the path is correct and the file exists.
- If the script fails importing `skimage.filters.threshold_otsu`, make sure `scikit-image` is installed (`pip install scikit-image`).

## Next steps / Improvements

- Add command-line argument parsing (argparse) to pass image path and options instead of editing the script.
- Add a `requirements.txt` or a `pyproject.toml` for reproducible installs.
- Add unit tests for the separability computation and mask-cleanup logic.
- Make the output filenames configurable and avoid overwriting existing results.

## License

This repository contains example code. Add a license file (e.g., MIT) if you intend to open-source it.

---

If you'd like, I can also:
- Add a `requirements.txt` file automatically.
- Replace the `__main__` block with an argparse-based CLI.
- Create a small example image and run the script to verify it produces the files.

Tell me which of these (if any) you'd like me to do next.