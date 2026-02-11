from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.chains.rag_chain import get_rag_chain

router = APIRouter()

class Question(BaseModel):
    query: str

try:
    rag_chain = get_rag_chain()
except Exception as e:
    rag_chain = None
    startup_error = str(e)

@router.post("/ask")
def ask(payload: Question):
    if rag_chain is None:
        raise HTTPException(
            status_code=500,
            detail="RAG system not initialized"
        )

    answer = rag_chain.invoke(payload.query)
    return {"answer": answer}
