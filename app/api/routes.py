# app/api/routes.py
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
from app.retriever.loader import load_and_chunk
from app.retriever.vectorstore import add_texts_dedup

router = APIRouter()

class LoadDocsRequest(BaseModel):
    paths: List[str]

@router.post("/load_docs")
def load_docs(req: LoadDocsRequest):
    pairs = load_and_chunk(req.paths)
    if not pairs:
        return {"added": 0, "message": "No valid files"}
    added = add_texts_dedup(pairs)
    return {"added": added}
