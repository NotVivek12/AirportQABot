"""FastAPI backend for the Airport Q&A Bot."""

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.vector_store import load_vector_store
from src.rag_chain import build_chain
from src.config import API_HOST, API_PORT

app = FastAPI(
    title="SkyPort Q&A API",
    description="Production-ready asynchronous API for the Airport RAG Bot"
)

# Global instances
chain = None
retriever = None

class ChatRequest(BaseModel):
    question: str

class SourceDoc(BaseModel):
    page_content: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]

@app.on_event("startup")
async def startup_event():
    global chain, retriever
    print("[API] Loading vector store and building RAG chain...")
    try:
        vector_store = load_vector_store()
        result = build_chain(vector_store)
        chain = result["chain"]
        retriever = result["retriever"]
        print("[API] Pipeline successfully initialized.")
    except Exception as e:
        print(f"[API] Error initializing pipeline: {e}")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not chain or not retriever:
        raise HTTPException(status_code=503, detail="Service is not ready. Please try again later.")
    
    try:
        # Asynchronous invocation for high efficiency
        answer = await chain.ainvoke(request.question)
        source_docs = await retriever.ainvoke(request.question)
        
        sources = [{"page_content": doc.page_content} for doc in source_docs]
        return ChatResponse(answer=answer, sources=sources)
    except Exception as e:
        print(f"[API] Error during chat processing: {e}")
        raise HTTPException(status_code=500, detail="Internal server error while processing the request.")

if __name__ == "__main__":
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=True)
