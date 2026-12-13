import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

MINILM_MODEL = "all-MiniLM-L6-v2"
GEMMA_EMBED_MODEL = "embeddinggemma-2:270m"
EMBEDDING_MODELS = {
    "EmbeddingGemma 2": GEMMA_EMBED_MODEL,
    "MiniLM-L6-v2": MINILM_MODEL,
}
LLM_MODEL = "qwen2.5:1.5b"
TOP_K = 6
SIMILARITY_THRESHOLD = 0.30
NOT_FOUND = "Not found in the uploaded documents."


def load_minilm():
    return SentenceTransformer(MINILM_MODEL)


def encode_texts(texts, model_name, minilm=None, on_progress=None):
    if model_name == MINILM_MODEL:
        vectors = minilm.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if on_progress:
            on_progress(1.0)
        return np.ascontiguousarray(vectors, dtype=np.float32)

    all_vectors = []
    total = len(texts)
    for i in range(0, total, 32):
        response = ollama.embed(model=model_name, input=texts[i : i + 32])
        all_vectors.extend(response["embeddings"])
        if on_progress:
            on_progress(min(i + 32, total) / total)
    vectors = np.ascontiguousarray(all_vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def embed_chunks(chunks, model_name, minilm=None, on_progress=None):
    texts = [
        f"{c['section']}\n{c['text']}" if c["section"] != "General" else c["text"]
        for c in chunks
    ]
    return encode_texts(texts, model_name, minilm, on_progress=on_progress)


class VectorStore:
    def __init__(self, model_name, minilm=None):
        self.model_name = model_name
        self.minilm = minilm
        self.index = None
        self.chunks = []

    def build(self, chunks, on_progress=None):
        vectors = embed_chunks(chunks, self.model_name, self.minilm, on_progress) if chunks else None
        self.load(chunks, vectors)

    def load(self, chunks, vectors):
        self.chunks = chunks
        if not chunks:
            self.index = None
            return
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, top_k=TOP_K, threshold=SIMILARITY_THRESHOLD):
        if self.index is None or self.index.ntotal == 0 or not query.strip():
            return []
        query_vec = encode_texts([query], self.model_name, self.minilm)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and float(score) >= threshold:
                results.append({**self.chunks[idx], "score": float(score)})
        return results


def ask_qwen(question, chunks, model=LLM_MODEL):
    if not chunks:
        yield NOT_FOUND
        return
    context = "\n\n".join(
        f"[{i}] {c['filename']} ({c['section']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the user's request directly using the provided document excerpts. "
                "You may summarize, compare, explain, and build Markdown tables from facts in the excerpts. "
                "Cite sources inline as [1], [2], etc. "
                "Do not invent facts outside the excerpts. "
                "If the topic of the question is completely absent from every excerpt, say: "
                f"{NOT_FOUND}"
            ),
        },
        {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
    ]
    stream = ollama.chat(
        model=model,
        messages=messages,
        stream=True,
        options={"temperature": 0.1, "num_ctx": 4096},
    )
    for part in stream:
        token = part["message"]["content"]
        if token:
            yield token
