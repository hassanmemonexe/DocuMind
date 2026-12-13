import json
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
APP_DIR = BENCH_DIR.parent / "app"
for path in (BENCH_DIR, APP_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets_loader import load_scifact, load_squad_v2
from plot_results import generate_plots
from rag import EMBEDDING_MODELS, SIMILARITY_THRESHOLD, TOP_K, VectorStore, ask_qwen, load_minilm

RESULTS_DIR = BENCH_DIR / "results"
LLM_SAMPLE_SIZE = 5


def is_match(hit, item):
    if hit["doc_id"] not in item["gold_ids"]:
        return False
    expected_section = item.get("expected_section")
    if expected_section:
        return hit["section"].lower() == expected_section.lower()
    return True


def evaluate_model(dataset, label, model_name, minilm):
    chunks = dataset["chunks"]
    queries = dataset["queries"]

    t0 = time.perf_counter()
    store = VectorStore(model_name, minilm=minilm)
    store.build(chunks)
    index_time = time.perf_counter() - t0

    dim = store.index.d if store.index is not None else 0
    index_size_kb = (len(chunks) * dim * 4) / 1024.0

    recall1 = 0
    recall_k = 0
    mrr_sum = 0.0
    ans_count = 0
    unans_count = 0
    rejected_count = 0
    ans_scores = []
    unans_scores = []
    query_times_ms = []
    llm_times = []
    llm_words = []

    for item in queries:
        q_start = time.perf_counter()
        hits = store.search(item["question"], top_k=TOP_K, threshold=-1.0)
        query_times_ms.append((time.perf_counter() - q_start) * 1000.0)

        top_score = hits[0]["score"] if hits else 0.0

        if item["answerable"]:
            ans_count += 1
            ans_scores.append(top_score)
            if hits and is_match(hits[0], item):
                recall1 += 1
            for rank, hit in enumerate(hits, start=1):
                if is_match(hit, item):
                    recall_k += 1
                    mrr_sum += 1.0 / rank
                    break

            if len(llm_times) < LLM_SAMPLE_SIZE:
                valid_hits = [h for h in hits if h["score"] >= SIMILARITY_THRESHOLD]
                l_start = time.perf_counter()
                answer = "".join(ask_qwen(item["question"], valid_hits))
                llm_times.append(time.perf_counter() - l_start)
                llm_words.append(len(answer.split()))
        else:
            unans_count += 1
            unans_scores.append(top_score)
            if top_score < SIMILARITY_THRESHOLD:
                rejected_count += 1

    return {
        "dataset": dataset["name"],
        "model": label,
        "top_k": TOP_K,
        "num_chunks": len(chunks),
        "embedding_dim": dim,
        "index_size_kb": round(index_size_kb, 2),
        "parse_time_s": dataset["parse_time_s"],
        "index_time_s": round(index_time, 3),
        "chunks_per_sec": round(len(chunks) / index_time, 2) if index_time > 0 else 0.0,
        "avg_query_ms": round(sum(query_times_ms) / len(query_times_ms), 2) if query_times_ms else 0.0,
        "avg_llm_time_s": round(sum(llm_times) / len(llm_times), 2) if llm_times else 0.0,
        "avg_output_words": round(sum(llm_words) / len(llm_words), 1) if llm_words else 0.0,
        "recall_at_1": round((recall1 / ans_count) * 100.0, 2) if ans_count else 0.0,
        "recall_at_k": round((recall_k / ans_count) * 100.0, 2) if ans_count else 0.0,
        "mrr": round((mrr_sum / ans_count) * 100.0, 2) if ans_count else 0.0,
        "avg_answerable_score": round(sum(ans_scores) / len(ans_scores), 3) if ans_scores else 0.0,
        "avg_unanswerable_score": round(sum(unans_scores) / len(unans_scores), 3) if unans_scores else None,
        "rejection_rate": round((rejected_count / unans_count) * 100.0, 2) if unans_count else None,
    }


def write_markdown_table(rows, path):
    headers = [
        "Dataset",
        "Model",
        "Chunks",
        "Dim",
        "Index KB",
        "Index (s)",
        "Query (ms)",
        "LLM (s)",
        "Recall@1",
        f"Recall@{TOP_K}",
        "MRR",
        "Reject %",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        reject = f"{r['rejection_rate']}%" if r["rejection_rate"] is not None else "-"
        vals = [
            r["dataset"],
            r["model"],
            str(r["num_chunks"]),
            str(r["embedding_dim"]),
            f"{r['index_size_kb']:.1f}",
            f"{r['index_time_s']:.2f}",
            f"{r['avg_query_ms']:.1f}",
            f"{r['avg_llm_time_s']:.2f}",
            f"{r['recall_at_1']:.1f}%",
            f"{r['recall_at_k']:.1f}%",
            f"{r['mrr']:.1f}%",
            reject,
        ]
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    minilm = load_minilm()
    datasets = [load_squad_v2(), load_scifact()]

    results = []
    for ds in datasets:
        for label, model_name in EMBEDDING_MODELS.items():
            print(f"Evaluating {label} on {ds['name']}...")
            row = evaluate_model(ds, label, model_name, minilm)
            results.append(row)

    json_path = RESULTS_DIR / "results.json"
    md_path = RESULTS_DIR / "summary.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown_table(results, md_path)
    generate_plots(results, RESULTS_DIR)
    print(f"Saved report tables and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
