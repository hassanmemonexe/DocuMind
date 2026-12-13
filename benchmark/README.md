# Benchmark

Compares the app's two embedding models, EmbeddingGemma 2 and all-MiniLM-L6-v2, on SQuAD v2.0 and BEIR SciFact using the app's own chunking and retrieval code. It measures Recall@1, Recall@6, MRR, rejection of unanswerable questions, indexing and query time, and index size.

Run it from the repository root with Ollama running:

```bash
pip install -r benchmark/requirements.txt
python benchmark/run_benchmark.py
```

Results are written to `results/`: `results.json`, `summary.md` and the figures. To redraw the figures only, run `python benchmark/plot_results.py`. The [report](../Project_and_Benchmark_Report.pdf) discusses the results.
