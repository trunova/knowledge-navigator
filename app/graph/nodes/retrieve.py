# from app.graph.state import ConversationState
from app.retriever.vectorstore import similarity_search
from app.retriever.rerank import rerank

DIST_THRESHOLD = 0.5 

def _format_context(pairs, max_chars=2800) -> str:
    """Ожидает пары (text, meta)."""
    parts, total = [], 0
    for text, meta in pairs:
        src = meta.get("source", "unknown")
        page = meta.get("page")
        tag = f"[{src}" + (f":{page}" if page else "") + "]"
        chunk = f"{tag}\n{text.strip()}"
        if total + len(chunk) > max_chars:
            break
        parts.append(chunk)
        total += len(chunk)
    return "\n\n".join(parts)


def retrieve_node(state):
    query = state["query"]
    prelim = similarity_search(query, k=30)  
    if not prelim:
        state["context"] = None
        return state

    prelim = [(t, m, d) for (t, m, d) in prelim if d <= DIST_THRESHOLD]
    if not prelim:
        state["context"] = None
        return state

    top_pairs = rerank(query, prelim, top_k=6)
    state["context"] = _format_context(top_pairs) if top_pairs else None
    return state

