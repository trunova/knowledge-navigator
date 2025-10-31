from app.graph.state import ConversationState

def memory_node(state: ConversationState) -> ConversationState:
    """Добавляет текущий запрос и ответ в историю."""
    history = state.get("history", [])
    history.append({"role": "user", "content": state["query"]})
    history.append({"role": "assistant", "content": state.get("answer", "")})
    state["history"] = history
    return state
