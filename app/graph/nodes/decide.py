from app.graph.state import ConversationState

def decide_node(state: ConversationState) -> str:
    """
    Проверяет, найден ли контекст. 
    Возвращает имя следующего узла графа.
    """
    if state["context"]:
        return "generate"
    else:
        return "generate" #web_search
