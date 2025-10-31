from app.graph.state import ConversationState

def web_search_node(state: ConversationState) -> ConversationState:
    """Имитирует веб-поиск при отсутствии внутреннего контекста."""
    query = state["query"]
    # TODO: подключить Tavily или DuckDuckGo API
    state["web_results"] = f"Веб-результаты по запросу: {query}"
    return state
