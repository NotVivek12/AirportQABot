"""Create, save, and load a FAISS vector store from document chunks."""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from src.config import EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR


def _get_embeddings():
    """Return a HuggingFace embedding model instance."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def create_vector_store(chunks):
    """Build a FAISS index from document chunks and persist it to disk.

    Args:
        chunks: list of LangChain Document objects.

    Returns:
        FAISS: The vector store instance.
    """
    embeddings = _get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Persist to disk so we can reload without re-embedding
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(FAISS_INDEX_DIR))
    print(f"[VectorStore] Created index with {vector_store.index.ntotal} vectors → saved to {FAISS_INDEX_DIR}")
    return vector_store


def load_vector_store():
    """Load a previously saved FAISS index from disk.

    Returns:
        FAISS: The loaded vector store instance.

    Raises:
        FileNotFoundError: If the index directory doesn't exist.
    """
    if not FAISS_INDEX_DIR.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {FAISS_INDEX_DIR}. "
            "Run the app once or call create_vector_store() first."
        )

    embeddings = _get_embeddings()
    vector_store = FAISS.load_local(
        str(FAISS_INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )
    print(f"[VectorStore] Loaded index with {vector_store.index.ntotal} vectors from {FAISS_INDEX_DIR}")
    return vector_store

def get_ensemble_retriever(vector_store, top_k=3):
    """Create an EnsembleRetriever combining FAISS and BM25.
    
    Args:
        vector_store: A loaded FAISS vector store.
        top_k: Number of documents to retrieve per retriever.
        
    Returns:
        EnsembleRetriever: The combined retriever.
    """
    faiss_retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    
    # Extract documents from the FAISS docstore to build the BM25 index
    docs = list(vector_store.docstore._dict.values())
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = top_k
    
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )
    return ensemble_retriever
