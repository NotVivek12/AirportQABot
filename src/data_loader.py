"""Load and chunk the airport knowledge base documents."""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import KNOWLEDGE_FILE, CHUNK_SIZE, CHUNK_OVERLAP


def load_documents():
    """Load the knowledge base file and split it into chunks.

    Returns:
        list[Document]: A list of LangChain Document chunks ready for embedding.
    """
    loader = TextLoader(str(KNOWLEDGE_FILE), encoding="utf-8")
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(raw_docs)
    print(f"[DataLoader] Loaded {len(raw_docs)} document(s) → {len(chunks)} chunks")
    return chunks
