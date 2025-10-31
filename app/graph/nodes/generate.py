from app.graph.state import ConversationState
from app.llm.factory import get_llm

llm = get_llm()

def generate_node(state: ConversationState) -> ConversationState:
    query = state["query"]
    context = state.get("context") or state.get("web_results")
    state["answer"] = llm.generate_answer(query=query, context=context)
    return state

