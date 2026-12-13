import sys
from pathlib import Path

from datasets import load_dataset

APP_DIR = Path(__file__).resolve().parent.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from documents import chunk_markdown, clean_markdown


def load_split(repo, name=None, preferred="test"):
    ds = load_dataset(repo, name) if name else load_dataset(repo)
    return ds[preferred] if preferred in ds else next(iter(ds.values()))


def tag_chunks(chunks, doc_id):
    return [{**chunk, "doc_id": doc_id} for chunk in chunks]


def load_squad_v2(max_docs=120, max_ans=80, max_unans=20):
    ds = load_split("rajpurkar/squad_v2", preferred="validation")
    context_to_id = {}
    indexed_titles = set()
    chunks = []
    answerable = []
    unanswerable = []

    for row in ds:
        title = row["title"]
        context = row["context"]
        if context not in context_to_id and len(context_to_id) < max_docs:
            doc_id = f"squad_{len(context_to_id)}"
            context_to_id[context] = doc_id
            indexed_titles.add(title)
            cleaned = clean_markdown(f"## {title}\n\n{context}")
            chunks.extend(tag_chunks(chunk_markdown(cleaned, f"{title}.txt"), doc_id))

        if context in context_to_id and row["answers"]["text"] and len(answerable) < max_ans:
            answerable.append(
                {
                    "question": row["question"],
                    "gold_ids": {context_to_id[context]},
                    "answerable": True,
                }
            )
        elif title not in indexed_titles and len(context_to_id) == max_docs and len(unanswerable) < max_unans:
            unanswerable.append(
                {
                    "question": row["question"],
                    "gold_ids": set(),
                    "answerable": False,
                }
            )

    return {
        "name": "SQuAD v2.0",
        "chunks": chunks,
        "queries": answerable + unanswerable,
        "parse_time_s": 0.0,
    }


def load_scifact(max_docs=300, max_queries=60):
    corpus_ds = load_split("mteb/scifact", "corpus", preferred="corpus")
    queries_ds = load_split("mteb/scifact", "queries", preferred="queries")
    qrels_ds = load_split("mteb/scifact", "default", preferred="test")

    qrels = {}
    for row in qrels_ds:
        if row["score"] > 0:
            qid = str(row.get("query-id", row.get("query_id")))
            cid = str(row.get("corpus-id", row.get("corpus_id")))
            qrels.setdefault(qid, set()).add(cid)

    query_texts = {str(row.get("_id", row.get("id"))): row["text"] for row in queries_ds}
    selected_queries = []
    needed_docs = set()
    for qid, gold_ids in qrels.items():
        if qid in query_texts and len(selected_queries) < max_queries:
            selected_queries.append(
                {"question": query_texts[qid], "gold_ids": gold_ids, "answerable": True}
            )
            needed_docs.update(gold_ids)

    corpus_rows = {}
    for row in corpus_ds:
        cid = str(row.get("_id", row.get("id")))
        if cid in needed_docs or len(corpus_rows) < max_docs:
            corpus_rows[cid] = row

    ordered_ids = [cid for cid in needed_docs if cid in corpus_rows] + [
        cid for cid in corpus_rows if cid not in needed_docs
    ]
    selected_ids = ordered_ids[:max_docs]

    chunks = []
    for cid in selected_ids:
        row = corpus_rows[cid]
        title = row.get("title") or "Abstract"
        cleaned = clean_markdown(f"## {title}\n\n{row['text']}")
        chunks.extend(tag_chunks(chunk_markdown(cleaned, f"{cid}.txt"), cid))

    return {
        "name": "BEIR SciFact",
        "chunks": chunks,
        "queries": selected_queries,
        "parse_time_s": 0.0,
    }

