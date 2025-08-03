from transformers import DistilBertTokenizer, DistilBertModel
import torch
import faiss
import numpy as np
import os

class RAGPipeline:
    def __init__(self, model_name="distilbert-base-uncased"):
        """Initialize RAG with DistilBERT and FAISS index."""
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertModel.from_pretrained(model_name)
        self.index = None
        self.documents = []

    def embed_text(self, texts):
        """Generate embeddings for a list of texts using DistilBERT."""
        if isinstance(texts, str):
            texts = [texts]
        inputs = self.tokenizer(texts, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].numpy()

    def build_index(self, text_dir):
        """Build FAISS index from extracted text files."""
        try:
            self.documents = []
            embeddings = []
            
            texts = []
            for filename in os.listdir(text_dir):
                if filename.endswith(".txt"):
                    with open(os.path.join(text_dir, filename), 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        if text:
                            self.documents.append(text)
                            texts.append(text)

            if not texts:
                raise ValueError("No valid text files found to index.")

            embeddings = self.embed_text(texts)
            embeddings = np.vstack(embeddings)
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
            self.index.add(embeddings)
        except Exception as e:
            print(f"Error building index: {e}")
            raise

    def query(self, question, k=1):
        """Answer a question using RAG."""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        if not question or not isinstance(question, str):
            raise ValueError("Invalid question provided.")

        query_embedding = self.embed_text(question)
        distances, indices = self.index.search(query_embedding, k)
        retrieved_docs = [self.documents[idx] for idx in indices[0]]

        # Simple extraction logic based on question
        response = retrieved_docs[0]  # Take the top document
        if "first 5 words" in question.lower():
            words = response.split()[:5]
            response = " ".join(words)

        return response

if __name__ == "__main__":
    rag = RAGPipeline()
    rag.build_index("../data/extracted_text")
    question = "What is the main topic?"
    answer = rag.query(question)
    print(f"Question: {question}\nAnswer: {answer}")