"""Put the statute chunk vectors in a ChromaDB vector database, and search them.

A statute longer than the model's limit was split into overlapping chunks when the vectors were made
(scripts/dense.py, 2026-10-14 runs), so one statute can have several vectors. Each vector is stored as one Chroma
entry with the statute it belongs to as metadata; a search returns chunks, and `statute_ranking` turns the chunk
scores into a ranking of whole statutes.

Reads  data/processed/emb/<model>/{statutes.npy, statute_chunks.tsv, queries_en_test.npy, queries_en_test_ids.txt}
Writes data/processed/chroma/  (two persistent collections per model, cosine and ip; rebuilt by this script, git-ignored)

Settings fixed here (decisions.md, 2026-11-18): cosine distance is set explicitly (Chroma's default is Euclidean);
HNSW (the approximate-search structure Chroma uses) gets ef_search larger than the number of chunks, so a search
can return every chunk; vectors are scaled to unit length before they go in (the saved fp16 vectors are only
approximately unit length). A second, "ip" variant (added after seeing the first equivalence result) stores the
saved vectors unscaled with inner-product distance, which is exactly the dot product the original runs used.

Usage: python scripts/vector_store.py            # build all three collections
       python scripts/vector_store.py bge-m3     # build one
Other scripts import `open_collection`, `add_collection`, `chunk_scores`, `load_inputs` and `statute_ranking` from here.
"""
import sys
from pathlib import Path

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMB = ROOT / "data" / "processed" / "emb"
CHROMA_DIR = ROOT / "data" / "processed" / "chroma"
MODELS = ["bge-m3", "multilingual-e5-large", "bge-large-en-v1.5"]
HNSW = {"space": "cosine", "ef_construction": 200, "ef_search": 4000, "max_neighbors": 32}
BATCH = 500  # entries per add() call (Chroma has a maximum batch size)


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load_inputs(model):
    """-> (chunk vectors, statute id of each chunk, chunk number within its statute, start/end char, query vectors, query ids)
    Vectors are scaled to unit length. Chunks of one statute are consecutive rows."""
    d = EMB / model
    vectors = unit(np.load(d / "statutes.npy"))
    rows = [line.rstrip("\n").split("\t") for line in open(d / "statute_chunks.tsv", encoding="utf-8")][1:]
    statute_ids = [r[1] for r in rows]
    spans = [(int(r[2]), int(r[3])) for r in rows]
    chunk_no, seen = [], {}
    for s in statute_ids:
        chunk_no.append(seen.get(s, 0))
        seen[s] = seen.get(s, 0) + 1
    assert len(statute_ids) == len(vectors), f"{model}: {len(statute_ids)} chunk rows but {len(vectors)} vectors"
    queries = unit(np.load(d / "queries_en_test.npy"))
    query_ids = (d / "queries_en_test_ids.txt").read_text(encoding="utf-8").split()
    assert len(query_ids) == len(queries)
    return vectors, statute_ids, chunk_no, spans, queries, query_ids


def client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=chromadb.Settings(anonymized_telemetry=False))


def collection_name(model, space="cosine"):
    return f"statutes_{model}" if space == "cosine" else f"statutes_{space}_{model}"


def open_collection(model, space="cosine"):
    return client().get_collection(collection_name(model, space), embedding_function=None)


def raw_inputs(model):
    """The saved vectors exactly as dense.py wrote them (not scaled): (chunk vectors, query vectors)"""
    return (np.load(EMB / model / "statutes.npy").astype(np.float32),
            np.load(EMB / model / "queries_en_test.npy").astype(np.float32))


def add_collection(name, vectors, statute_ids, spans, space="ip"):
    """Load any chunk vectors into a fresh Chroma collection `name` (3-512 characters from a-z A-Z 0-9 . _ -).
    vectors: (chunks x dim) array, statute_ids / spans: one entry per row, chunks of one statute consecutive.
    HNSW search effort is set above the number of chunks, so a search can return every chunk. Returns the collection."""
    chunk_no, seen = [], {}
    for s in statute_ids:
        chunk_no.append(seen.get(s, 0))
        seen[s] = seen.get(s, 0) + 1
    vectors = np.asarray(vectors, dtype=np.float32)
    c = client()
    try:
        c.delete_collection(name)
    except Exception:  # not there yet
        pass
    col = c.create_collection(name, configuration={"hnsw": dict(HNSW, space=space, ef_search=max(HNSW["ef_search"], len(vectors) + 100))},
                              embedding_function=None)
    for i in range(0, len(vectors), BATCH):
        sl = slice(i, i + BATCH)
        col.add(ids=[str(r) for r in range(len(vectors))][sl], embeddings=vectors[sl],
                metadatas=[{"statute_id": statute_ids[r], "chunk_no": chunk_no[r], "start_char": spans[r][0], "end_char": spans[r][1]}
                           for r in range(len(vectors))][sl])
    assert col.count() == len(vectors)
    return col


def build(model, space="cosine"):
    vectors, statute_ids, chunk_no, spans, _, _ = load_inputs(model)
    if space == "ip":
        vectors = raw_inputs(model)[0]
    c = client()
    name = collection_name(model, space)
    try:
        c.delete_collection(name)
    except Exception:  # not there yet
        pass
    col = c.create_collection(name, configuration={"hnsw": dict(HNSW, space=space)}, embedding_function=None)
    for i in range(0, len(vectors), BATCH):
        sl = slice(i, i + BATCH)
        col.add(ids=[str(r) for r in range(len(vectors))][sl], embeddings=vectors[sl],
                metadatas=[{"statute_id": statute_ids[r], "chunk_no": chunk_no[r],
                            "start_char": spans[r][0], "end_char": spans[r][1]}
                           for r in range(len(vectors))][sl])
    assert col.count() == len(vectors)
    n_statutes = len(set(statute_ids))
    print(f"{model}: {col.count()} chunk vectors from {n_statutes} statutes ({len(vectors) - n_statutes} extra chunks) "
          f"-> {CHROMA_DIR.relative_to(ROOT)} collection {name} ({space})")


def chunk_scores(col, queries, batch=50):
    """Similarity of every query to every chunk (1 - Chroma's distance: cosine, or the dot product for the ip variant): (queries x chunks) matrix.
    Chunk row r is the entry with id str(r). Asks for all chunks of the collection."""
    n = col.count()
    out = np.zeros((len(queries), n), dtype=np.float32)
    for i in range(0, len(queries), batch):
        r = col.query(query_embeddings=queries[i:i + batch], n_results=n, include=["distances"])
        for j, (ids, dist) in enumerate(zip(r["ids"], r["distances"])):
            assert len(ids) == n, "Chroma returned fewer chunks than requested"
            out[i + j, np.array(ids, dtype=int)] = 1.0 - np.array(dist, dtype=np.float32)
    return out


def statute_starts(statute_ids):
    """Row index of the first chunk of each statute, and the statute ids in that order."""
    starts = [i for i in range(len(statute_ids)) if i == 0 or statute_ids[i] != statute_ids[i - 1]]
    return starts, [statute_ids[i] for i in starts]


def statute_ranking(scores, statute_ids, depth=100, rule="best"):
    """Turn chunk scores (queries x chunks) into a ranking of statutes: {query index: [(statute id, score), ...]}.
    Rules for combining one statute's chunk scores: best (max), top2 (mean of the two best; a one-chunk statute keeps
    its score), mean (mean of all), rrf (sum of 1/(60 + rank of the chunk among all chunks of that query))."""
    starts, ids = statute_starts(statute_ids)
    ends = starts[1:] + [len(statute_ids)]
    if rule == "best":
        agg = np.maximum.reduceat(scores, starts, axis=1)
    elif rule == "mean":
        agg = np.add.reduceat(scores, starts, axis=1) / np.array([e - s for s, e in zip(starts, ends)])
    elif rule == "top2":
        agg = np.empty((len(scores), len(starts)), dtype=np.float32)
        for k, (s, e) in enumerate(zip(starts, ends)):
            part = np.sort(scores[:, s:e], axis=1)[:, ::-1][:, :2]
            agg[:, k] = part.mean(axis=1)
    elif rule == "rrf":
        rank = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1) + 1  # 1 = best chunk
        agg = np.add.reduceat(1.0 / (60.0 + rank), starts, axis=1)
    else:
        raise ValueError(rule)
    order = np.argsort(-agg, axis=1, kind="stable")[:, :depth]
    return {q: [(ids[j], float(agg[q, j])) for j in order[q]] for q in range(len(scores))}


if __name__ == "__main__":
    for m in (sys.argv[1:] or MODELS):
        assert m in MODELS, f"unknown model {m}; choose from {MODELS}"
        build(m, "cosine")
        build(m, "ip")
