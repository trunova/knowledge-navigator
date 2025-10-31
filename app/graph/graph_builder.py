from langgraph.graph import StateGraph, END
from app.graph.state import ConversationState
from app.graph.nodes.retrieve import retrieve_node
from app.graph.nodes.decide import decide_node  
from app.graph.nodes.web_search import web_search_node
from app.graph.nodes.generate import generate_node
from app.graph.nodes.memory import memory_node

def build_conversation_graph():
    graph = StateGraph(ConversationState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate", generate_node)
    graph.add_node("memory", memory_node)

    graph.set_entry_point("retrieve")

    graph.add_conditional_edges(
        "retrieve",
        decide_node,                 
        {"generate": "generate", "web_search": "web_search"}
    )

    graph.add_edge("web_search", "generate")
    graph.add_edge("generate", "memory")
    graph.add_edge("memory", END)

    return graph.compile()
