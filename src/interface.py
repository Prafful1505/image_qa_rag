import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import cv2
from src.ocr import extract_text_from_image
from src.preprocess import preprocess_image
from src.rag_pipeline import RAGPipeline
from src.utils import ensure_dir

class ImageQAApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image-Based Q&A")
        self.root.geometry("600x400")

        # Initialize RAG pipeline
        self.rag = None
        self.text_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "extracted_text")
        ensure_dir(self.text_dir)
        self.image_path = None

        # GUI Elements
        self.upload_button = tk.Button(root, text="Upload Image", command=self.upload_image)
        self.upload_button.pack(pady=10)

        self.submit_button = tk.Button(root, text="Submit", command=self.process_image, state="disabled")
        self.submit_button.pack(pady=5)

        self.text_display = scrolledtext.ScrolledText(root, width=70, height=10, wrap=tk.WORD)
        self.text_display.pack(pady=10)

        self.question_label = tk.Label(root, text="Ask a question:")
        self.question_label.pack()
        self.question_entry = tk.Entry(root, width=50)
        self.question_entry.pack(pady=5)

        self.ask_button = tk.Button(root, text="Ask", command=self.ask_question, state="disabled")
        self.ask_button.pack(pady=5)

        self.exit_button = tk.Button(root, text="Exit", command=root.quit)
        self.exit_button.pack(pady=10)

    def upload_image(self):
        """Open file dialog to upload an image."""
        self.image_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg")]
        )
        if self.image_path:
            self.text_display.delete(1.0, tk.END)
            self.text_display.insert(tk.END, f"Selected image: {os.path.basename(self.image_path)}\n")
            self.submit_button.config(state="normal")
            self.ask_button.config(state="disabled")  # Disable until processed
            self.rag = None  # Reset RAG pipeline

    def process_image(self):
        """Process the uploaded image and extract text."""
        if not self.image_path:
            messagebox.showerror("Error", "Please upload an image first!")
            return

        try:
            # Preprocess and save temporary image
            processed_img = preprocess_image(self.image_path)
            temp_path = os.path.join(os.path.dirname(self.image_path), "temp_processed.jpg")
            cv2.imwrite(temp_path, processed_img)

            # Extract text
            text, output_path = extract_text_from_image(temp_path, self.text_dir)
            original_name = os.path.splitext(os.path.basename(self.image_path))[0] + '.txt'
            new_output_path = os.path.join(self.text_dir, original_name)
            os.rename(output_path, new_output_path)
            os.remove(temp_path)  # Clean up temp file

            # Display extracted text
            self.text_display.delete(1.0, tk.END)
            self.text_display.insert(tk.END, f"Extracted text from {os.path.basename(self.image_path)}:\n{text}\n")

            # Initialize RAG pipeline
            self.rag = RAGPipeline()
            self.rag.build_index(self.text_dir)
            self.ask_button.config(state="normal")
            self.submit_button.config(state="disabled")  # Disable submit after processing
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image: {e}")

    def ask_question(self):
        """Query the RAG pipeline with the user's question."""
        if not self.rag:
            messagebox.showerror("Error", "Please process an image first!")
            return

        question = self.question_entry.get().strip()
        if not question:
            messagebox.showwarning("Warning", "Please enter a question!")
            return

        try:
            answer = self.rag.query(question, k=1)
            self.text_display.insert(tk.END, f"\nQuestion: {question}\nAnswer: {answer}\n")
            self.question_entry.delete(0, tk.END)  # Clear the entry
        except ValueError as e:
            messagebox.showerror("Error", f"Query error: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageQAApp(root)
    root.mainloop()