# DocuMind

Ask questions about your own documents and get answers that cite their sources without your documents leaving your machine.

![DocuMind interface](app/screenshot.png)

## Using the interface

1. **Upload documents.** Drop one or more PDF, DOCX, PPTX or TXT files into the sidebar. A progress bar shows them being read and indexed. Files you add later are indexed on their own; files already indexed are reused.
2. **Pick an embedding model.** Use the dropdown in the question bar to choose **EmbeddingGemma 2** (more accurate) or **MiniLM-L6-v2** (faster); the [report](Project_and_Benchmark_Report.pdf) compares them. Both are ready as soon as indexing finishes, so you can switch between questions.
3. **Ask a question.** Type it in the bar at the bottom and press Enter or **↑**. The answer appears as it is written, with citations like \[1\], \[2\].
4. **Check the sources.** Open **Sources** under an answer to see each passage used, with its file name, section and similarity score.
5. **Change files or clear the chat.** Removing a file with its **✕** drops it from the search right away, and your chat stays. **Clear chat** empties the conversation and keeps your files.

If the documents don't cover the question, DocuMind replies "Not found in the uploaded documents." instead of guessing.

## Folder structure

```
DocuMind/
├── app/
│   ├── app.py                       Streamlit interface and chat flow
│   ├── documents.py                 Markdown conversion, cleaning, chunking
│   ├── rag.py                       Embeddings, FAISS retrieval, answer generation
│   └── styles.css                   Interface styling
├── benchmark/                       Embedding model comparison (code, results, figures)
├── .streamlit/config.toml           Interface theme
├── Project_and_Benchmark_Report.pdf Design, evaluation and results
├── requirements.txt
├── TEAM.md
├── LICENSE
└── NOTICE
```

## App architecture

```mermaid
flowchart LR
    U(["User"]) --> UI["Streamlit interface<br/>app.py"]
    UI --> DOC["Document processing<br/>documents.py"]
    DOC --> MID["MarkItDown"]
    UI --> RAG["Retrieval and answering<br/>rag.py"]
    RAG --> IDX[("FAISS indexes<br/>one per embedding model")]
    RAG --> ST["sentence-transformers<br/>all-MiniLM-L6-v2"]
    RAG --> OL["Ollama<br/>embeddinggemma-2:270m<br/>qwen2.5:1.5b"]
```

Everything runs in one local process, plus the Ollama server. A question is embedded with the selected model, the six closest passages with cosine similarity of at least 0.30 are retrieved, and Qwen2.5 answers from them with citations.

## Document life cycle

```mermaid
stateDiagram-v2
    [*] --> Uploaded: added in the sidebar
    Uploaded --> Chunked: converted to Markdown, cleaned, split by heading
    Chunked --> Cached: embedded once with both models
    Cached --> Searchable: added to both FAISS indexes
    note right of Searchable: answers questions with either model
    Searchable --> Discarded: file removed
    Discarded --> [*]
```

A file is converted and embedded only once, when it is added. Removing it drops its cached chunks and vectors, and the indexes are reassembled without re-embedding the other files. Nothing is written to disk: documents, chunks and indexes exist only while the session is open.

## Installation and setup

**Requirements:** Python 3.10+ (tested on 3.14) and [Ollama](https://ollama.com).

1. Get the code and install the dependencies:

   ```bash
   git clone https://github.com/hassanmemonexe/DocuMind.git
   cd DocuMind
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Download the two Ollama models and make sure Ollama is running:

   ```bash
   ollama pull qwen2.5:1.5b
   ollama pull embeddinggemma-2:270m
   ```

3. Start the app from the repository root, so the theme in `.streamlit/` is applied:

   ```bash
   streamlit run app/app.py
   ```

   Then open http://localhost:8501. The first run also downloads all-MiniLM-L6-v2 from Hugging Face.

## Team and license

Developed by Areeba Muhammad and Muhammad Hassan; see [TEAM.md](TEAM.md). The code is licensed under the [Apache License 2.0](LICENSE). The models are not included and are covered by their own licenses.
