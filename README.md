# Image-Based Question Answering with RAG

A system that extracts text from images using OCR (Tesseract) and answers queries using a Retrieval-Augmented Generation (RAG) pipeline with DistilBERT.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Install Tesseract OCR (see Prerequisites in the response).
3. Place images in `data/images/`.

## Usage
Run `python src/main.py` to process images and start the Q&A loop.

## Tech Stack
- Python, OpenCV, Tesseract (OCR)
- Transformers (DistilBERT), FAISS (RAG), PyTorch (Deep Learning)