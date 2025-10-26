# Adaptive CLAHE Otsu + Edge-Aware Mask Cleanup for Fundus Image Enhancement
# This script enhances fundus images using adaptive CLAHE parameters and segments
# retinal features with Otsu thresholding and edge-aware cleanup.

import cv2
import numpy as np
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt

def compute_separability(image_gray):
    """Compute Otsu's separability score (eta) for histogram."""
    hist = cv2.calcHist([image_gray], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    mu_t = np.sum(np.arange(256) * hist)
    sigma_t2 = np.sum(((np.arange(256) - mu_t) ** 2) * hist)
    thresh = threshold_otsu(image_gray)
    w0 = np.sum(hist[:thresh+1])
    w1 = 1 - w0
    if w0 == 0 or w1 == 0:
        return 0.0
    mu0 = np.sum(np.arange(thresh+1) * hist[:thresh+1]) / w0
    mu1 = np.sum(np.arange(thresh+1, 256) * hist[thresh+1:]) / w1
    sigma_b2 = w0 * w1 * (mu0 - mu1) ** 2
    eta = sigma_b2 / sigma_t2 if sigma_t2 > 0 else 0.0
    return eta

def adaptive_clahe_otsu_eamc(image_path, color_space='HSV'):
    """Apply Adaptive CLAHE, Otsu thresholding, and Edge-Aware Mask Cleanup."""
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found.")
    
    # Convert to color space
    if color_space == 'HSV':
        converted = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        luminance_channel = 2  # V channel
    elif color_space == 'LAB':
        converted = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        luminance_channel = 0  # L channel
    else:
        raise ValueError("Invalid color space. Use 'HSV' or 'LAB'.")
    
    # Extract luminance
    lum = converted[:, :, luminance_channel]
    
    # Compute separability
    eta = compute_separability(lum)
    print(f"Separability (η): {eta:.3f}")
    
    # Adaptive CLAHE parameters
    if eta < 0.4:
        clip_limit = 4.0
        tile_size = (4, 4)
    elif eta < 0.7:
        clip_limit = 2.5
        tile_size = (6, 6)
    else:
        clip_limit = 1.5
        tile_size = (8, 8)
    print(f"CLAHE Parameters - Clip Limit: {clip_limit}, Tile Size: {tile_size}")
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    enhanced_lum = clahe.apply(lum)
    converted[:, :, luminance_channel] = enhanced_lum
    if color_space == 'HSV':
        enhanced_img = cv2.cvtColor(converted, cv2.COLOR_HSV2BGR)
    else:
        enhanced_img = cv2.cvtColor(converted, cv2.COLOR_LAB2BGR)
    
    # Otsu thresholding
    _, otsu_mask = cv2.threshold(enhanced_lum, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Sobel edge detection
    enhanced_gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(enhanced_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(enhanced_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobelx, sobely)
    sobel = cv2.convertScaleAbs(sobel)
    _, edge_map = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Edge-Aware Mask Cleanup
    cleaned_mask = cv2.bitwise_and(otsu_mask, edge_map)
    
    # Overlay for visualization
    overlay = enhanced_img.copy()
    overlay[cleaned_mask == 255] = (0, 255, 0)  # Green overlay
    
    # Save results
    cv2.imwrite('enhanced.jpg', enhanced_img)
    cv2.imwrite('otsu_mask.jpg', otsu_mask)
    cv2.imwrite('cleaned_mask.jpg', cleaned_mask)
    cv2.imwrite('overlay.jpg', overlay)
    
    return img, enhanced_img, otsu_mask, cleaned_mask, overlay

def display_results(original, enhanced, otsu_mask, cleaned_mask, overlay):
    """Display results using Matplotlib."""
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.title('Original Image')
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.title('Enhanced Image (ACO)')
    plt.imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.title('Otsu Mask')
    plt.imshow(otsu_mask, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.title('Cleaned Mask (EAMC)')
    plt.imshow(cleaned_mask, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.title('Overlay (Enhanced + Cleaned Mask)')
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Specify image path
    image_path = 'fundus_image.jpg'  # Replace with your image path
    try:
        # Run the pipeline
        original, enhanced, otsu_mask, cleaned_mask, overlay = adaptive_clahe_otsu_eamc(image_path, color_space='HSV')
        # Display results
        display_results(original, enhanced, otsu_mask, cleaned_mask, overlay)
    except Exception as e:
        print(f"Error: {e}")