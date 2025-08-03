import cv2
import numpy as np

def preprocess_image(image_path, resize_scale=2.0, blur_kernel=(5, 5), morph_kernel_size=(3, 3)):
    """Preprocess image for better OCR results."""
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image at {image_path}")

        # Resize for consistency
        img = cv2.resize(img, None, fx=resize_scale, fy=resize_scale, interpolation=cv2.INTER_CUBIC)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Enhance contrast
        gray = cv2.equalizeHist(gray)

        # Noise reduction
        gray = cv2.GaussianBlur(gray, blur_kernel, 0)

        # Adaptive thresholding
        processed = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        # Morphological transformation (dilation) to enhance text
        kernel = np.ones(morph_kernel_size, np.uint8)
        processed = cv2.dilate(processed, kernel, iterations=1)

        return processed
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        raise

if __name__ == "__main__":
    image_path = "../data/images/sample.png"  # Updated to PNG
    processed_img = preprocess_image(image_path)
    cv2.imwrite("../data/images/processed_sample.jpg", processed_img)