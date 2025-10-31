from typing import List, Tuple
from sentence_transformers import CrossEncoder

_model = None

def get_reranker():
    global _model
    if _model is None:
        _model = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
    return _model

def rerank(query: str, docs_with_dist: List[Tuple[str, dict, float]], top_k: int = 5) -> List[Tuple[str, dict]]:
    """
    Вход: [(text, meta, dist), ...]
    Выход: [(text, meta), ...] отсортировано по score CrossEncoder (убывание)
    """
    if not docs_with_dist:
        return []
    ce = get_reranker()
    pairs = [(query, t) for (t, _, _) in docs_with_dist]
    scores = ce.predict(pairs).tolist()
    ranked = sorted(zip(docs_with_dist, scores), key=lambda x: x[1], reverse=True)
    return [(t, m) for ((t, m, _), _) in ranked[:top_k]]
