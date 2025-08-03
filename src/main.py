import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.ocr import extract_text_from_image
from src.preprocess import preprocess_image
from src.rag_pipeline import RAGPipeline
from src.utils import ensure_dir, list_images
import cv2

def main():
    """Main function to process images and run interactive Q&A."""
    try:
        # Directories
        base_dir = os.path.dirname(os.path.dirname(__file__))
        image_dir = os.path.join(base_dir, "data", "images")
        text_dir = os.path.join(base_dir, "data", "extracted_text")
        ensure_dir(image_dir)
        ensure_dir(text_dir)

        # Process all images
        image_files = list_images(image_dir)
        if not image_files:
            print("No images found in the directory.")
            return

        for image_file in image_files:
            image_path = os.path.join(image_dir, image_file)
            print(f"Processing {image_file}...")

            # Preprocess and save
            processed_img = preprocess_image(image_path)
            temp_path = os.path.join(image_dir, "temp_processed.jpg")
            cv2.imwrite(temp_path, processed_img)

            # Extract text using original filename
            text, output_path = extract_text_from_image(temp_path, text_dir)
            # Rename the output file to match the original image
            original_name = os.path.splitext(image_file)[0] + '.txt'
            new_output_path = os.path.join(text_dir, original_name)
            os.rename(output_path, new_output_path)
            print(f"Extracted text saved to {new_output_path}")
            os.remove(temp_path)  # Clean up temp file

        # Initialize RAG pipeline
        rag = RAGPipeline()
        rag.build_index(text_dir)

        # Interactive Q&A
        print("\nWelcome to Image-Based Q&A! Ask questions about the processed images or type 'exit' to quit.")
        while True:
            question = input("Ask a question: ")
            if question.lower() == "exit":
                break
            try:
                answer = rag.query(question, k=3)  # Retrieve top 3 documents
                print(f"Answer: {answer}")
            except ValueError as e:
                print(f"Error: {e}")
    except Exception as e:
        print(f"An error occurred in the main pipeline: {e}")

if __name__ == "__main__":
    main()