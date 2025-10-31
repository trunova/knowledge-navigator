import os, uuid
from typing import List, Dict, Optional, Tuple
import chromadb
from app.retriever.embedder import embed_texts, embed_query

CHROMA_DIR = os.getenv("CHROMA_DIR", "./data/chroma")
COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_navigator")

_client = None
_collection = None

def _get_client():
    global _client
    if _client is None:
        os.makedirs(CHROMA_DIR, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client

def get_collection():
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=COLLECTION, metadata={"hnsw:space": "cosine"}
        )
    return _collection

def _existing_hashes_for_doc(doc_id: str) -> set:
    coll = get_collection()
    results = coll.get(where={"doc_id": {"$eq": doc_id}}, include=["metadatas"])
    metas = results.get("metadatas", [])
    hashes = set()
    for m in metas:
        if isinstance(m, dict) and "hash" in m:
            hashes.add(m["hash"])
    return hashes

def add_texts_dedup(pairs: List[Tuple[str, Dict]], batch_size: int = 128) -> int:
    if not pairs:
        return 0
    coll = get_collection()

    pairs_by_doc: Dict[str, List[Tuple[str, Dict]]] = {}
    for txt, meta in pairs:
        pairs_by_doc.setdefault(meta.get("doc_id", "default"), []).append((txt, meta))

    added = 0
    for doc_id, items in pairs_by_doc.items():
        existing = _existing_hashes_for_doc(doc_id)
        to_add = [(t, m) for (t, m) in items if m.get("hash") not in existing]
        if not to_add:
            continue

        for i in range(0, len(to_add), batch_size):
            batch = to_add[i:i+batch_size]
            texts = [t for t, _ in batch]
            metas = [m for _, m in batch]
            ids = [str(uuid.uuid4()) for _ in batch]
            embs = embed_texts(texts)
            coll.add(ids=ids, documents=texts, metadatas=metas, embeddings=embs)
            added += len(batch)
    return added

def similarity_search(query: str, k: int = 5, where: Optional[Dict] = None) -> List[Tuple[str, Dict, float]]:
    coll = get_collection()
    q_emb = embed_query(query)

    args = {
        "query_embeddings": [q_emb],
        "n_results": k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:  
        args["where"] = where

    res = coll.query(**args)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    return list(zip(docs, metas, dists))
