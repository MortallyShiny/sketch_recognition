import cv2
import numpy as np
from PIL import Image
from typing import Tuple


def preprocess_canvas_image(
    pil_image: Image.Image, 
    target_size: Tuple[int, int] = (64, 64)
) -> np.ndarray:
    """
    Preprocess a PIL image from the canvas for CNN prediction.
    
    Args:
        pil_image: PIL Image from the drawing canvas
        target_size: Target size for the CNN input
        
    Returns:
        Preprocessed image batch ready for model prediction
    """
    # Convert PIL Image to OpenCV format (BGR)
    opencv_image = np.array(pil_image)
    
    # Convert RGB to BGR (OpenCV uses BGR)
    opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_RGB2BGR)
    
    # Preprocess the image
    processed = _preprocess_image(opencv_image, target_size)
    
    # Convert to batch format [1, H, W, C]
    batch = np.expand_dims(processed, axis=0)
    
    return batch.astype(np.float32)


def _preprocess_image(
    image: np.ndarray, 
    target_size: Tuple[int, int] = (64, 64)
) -> np.ndarray:
    """
    Internal image preprocessing pipeline.
    
    Args:
        image: Input image as numpy array
        target_size: Target size for resizing
        
    Returns:
        Preprocessed grayscale image
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Invert if needed (ensure black strokes on white background)
    if np.mean(gray) < 127:
        gray = 255 - gray
    
    # Find the bounding box of the drawing
    bbox = _largest_contour_bbox(gray)
    
    if bbox is not None:
        x, y, w, h = bbox
        # Add some padding around the drawing
        padding = max(w, h) // 8
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(gray.shape[1] - x, w + 2 * padding)
        h = min(gray.shape[0] - y, h + 2 * padding)
        
        # Crop to the drawing area
        cropped = gray[y:y+h, x:x+w]
    else:
        # If no contours found, use the entire image
        cropped = gray
    
    # Pad to square while maintaining aspect ratio
    squared = _pad_to_square(cropped)
    
    # Resize to target size
    resized = cv2.resize(squared, target_size, interpolation=cv2.INTER_AREA)
    
    # Normalize to [0, 1] range
    normalized = resized.astype(np.float32) / 255.0
    
    # Invert so strokes are white and background black (common in sketch datasets)
    normalized = 1.0 - normalized
    
    # Add channel dimension [H, W, 1]
    normalized = np.expand_dims(normalized, axis=-1)
    
    return normalized


def _largest_contour_bbox(image: np.ndarray) -> tuple | None:
    """
    Find bounding box of the largest contour in the image.
    
    Args:
        image: Grayscale image
        
    Returns:
        (x, y, width, height) of bounding box or None if no contours found
    """
    # Threshold to binary
    _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Find the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Get bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    return (x, y, w, h)


def _pad_to_square(image: np.ndarray, bg_value: int = 255) -> np.ndarray:
    """
    Pad an image to square shape while maintaining aspect ratio.
    
    Args:
        image: Input image
        bg_value: Background value for padding
        
    Returns:
        Square image
    """
    h, w = image.shape[:2]
    
    # If already square, return as is
    if h == w:
        return image
    
    # Determine the size of the square
    size = max(h, w)
    
    # Create square canvas
    if len(image.shape) == 3:
        square = np.full((size, size, image.shape[2]), bg_value, dtype=image.dtype)
    else:
        square = np.full((size, size), bg_value, dtype=image.dtype)
    
    # Calculate padding
    pad_h = (size - h) // 2
    pad_w = (size - w) // 2
    
    # Place the image in the center
    square[pad_h:pad_h+h, pad_w:pad_w+w] = image
    
    return square


if __name__ == "__main__":
    # Test the preprocessing
    test_image = Image.new("RGB", (320, 320), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(test_image)
    draw.rectangle([50, 50, 150, 150], fill="black")
    
    processed = preprocess_canvas_image(test_image)
    print(f"Processed shape: {processed.shape}")
    print(f"Value range: [{processed.min():.3f}, {processed.max():.3f}]")