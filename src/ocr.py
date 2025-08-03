import cv2
import pytesseract
from PIL import Image
import os

def extract_text_from_image(image_path, output_dir):
    """Extract text from an image using Tesseract OCR.
    
    Args:
        image_path (str): Path to the input image.
        output_dir (str): Directory to save extracted text.
    
    Returns:
        tuple: Extracted text and path to the saved text file.
    
    Raises:
        ValueError: If image cannot be loaded.
        Exception: For other processing errors.
    """
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image at {image_path}")

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply basic thresholding
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

        # Extract text
        text = pytesseract.image_to_string(thresh)

        # Save extracted text
        filename = os.path.basename(image_path).split('.')[0] + '.txt'
        output_path = os.path.join(output_dir, filename)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)

        return text, output_path
    except Exception as e:
        print(f"Error in OCR extraction: {e}")
        raise

if __name__ == "__main__":
    # Test the function
    image_path = "../data/images/sample.jpg"
    output_dir = "../data/extracted_text"
    os.makedirs(output_dir, exist_ok=True)
    text, output_path = extract_text_from_image(image_path, output_dir)
    print(f"Extracted text saved to {output_path}:\n{text}")