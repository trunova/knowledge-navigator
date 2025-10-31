# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from app.graph.graph_builder import build_conversation_graph
from app.graph.state import ConversationState
from app.api.routes import router as api_router

app = FastAPI(title="Knowledge Navigator")
app.include_router(api_router)  

graph = build_conversation_graph()

class AskRequest(BaseModel):
    query: str
    history: list[dict] | None = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
async def ask(req: AskRequest):
    state: ConversationState = {
        "query": req.query,
        "context": None,
        "web_results": None,
        "answer": None,
        "history": req.history or [],
    }
    result = graph.invoke(state)
    return {"answer": result["answer"], "history": result["history"]}
