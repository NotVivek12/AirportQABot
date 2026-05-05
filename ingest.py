"""Data ingestion script to index the knowledge base."""

from src.data_loader import load_documents
from src.vector_store import create_vector_store

def ingest_data():
    print("🚀 Starting data ingestion process...")
    print("1. Loading documents from knowledge base...")
    chunks = load_documents()
    
    print(f"2. Embedding and creating FAISS index from {len(chunks)} chunks...")
    vector_store = create_vector_store(chunks)
    
    print("✅ Ingestion complete! The vector store is updated and ready to be used by the API.")
    print("Note: You need to restart the FastAPI server (api.py) to load the newly created index.")

if __name__ == "__main__":
    ingest_data()
