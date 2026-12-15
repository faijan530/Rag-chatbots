# Advanced RAG System

A beginner-friendly document question-answering app built with Python and Streamlit. Upload PDF or TXT files, ask questions about their contents, and see which source files were used. The answer pipeline is instructed to use retrieved document text only and to say when the documents do not contain the answer.

The project uses local Hugging Face embeddings and FAISS for retrieval. Gemini is used only to generate an answer from the retrieved excerpts. OpenAI APIs are not used.

## How it works

1. The Streamlit app saves uploaded PDF and TXT files in `documents/`.
2. `src/document_loader.py` extracts text and source metadata.
3. `src/chunking.py` splits text into overlapping chunks.
4. `src/embeddings.py` creates CPU embeddings; `src/vector_store.py` stores vectors in FAISS and maps them to their documents.
5. `src/retrieval.py` combines FAISS semantic retrieval and BM25 keyword retrieval with Reciprocal Rank Fusion (RRF).
6. `src/reranking.py` can optionally rerank results with a BGE cross-encoder. It is off by default.
7. `src/rag_pipeline.py` passes retrieved excerpts to Gemini, adds source filenames, and abstains if retrieval returns no evidence.
8. `src/evaluation.py` provides retrieval metrics, manual answer-review helpers, and redacted local JSONL logging.

## Project structure

```text
advanced_rag_system/
├── documents/             # Uploaded PDF/TXT files (created at runtime; ignored by Git)
├── vectorstore/           # FAISS index and JSON document mapping (ignored by Git)
├── logs/                  # Local interaction log (created at runtime; ignored by Git)
├── src/
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── gemini.py
│   ├── rag_pipeline.py
│   └── evaluation.py
├── tests/
├── app.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.14 was used to verify this project.
- Windows PowerShell commands are shown below.
- Internet access is needed the first time Hugging Face models are downloaded.
- Gemini questions require a Google API key. Model availability, pricing, quotas, and provider data policies can change; check Google's current documentation before use.

## Setup

Open PowerShell in this project folder, then create and activate a virtual environment:

```powershell
py -3.14 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you do not already have a `.env` file, create one from the example:

```powershell
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
} else {
    Write-Output ".env already exists; leaving it unchanged."
}
```

Edit `.env` and replace `your_google_api_key_here` with your own key. Keep `.env` private; it is excluded by `.gitignore`. `GEMINI_MODEL` can be set there as well. The application does not contain a hard-coded API key.

## Run the application

```powershell
python -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

1. Select PDF and/or TXT files, then click **Process documents**.
2. Wait for the processing status to complete. On first use, the embedding model may need to download.
3. Enter a question and click **Ask**. The question and retrieved excerpts are sent to Gemini to generate the answer.
4. Review the answer and its source filenames. If BGE reranking is enabled, its model may also need to download; the app displays a warning if reranking falls back.

The embedding model runs locally on CPU. BGE reranking is optional and disabled by default to reduce memory use. Uploaded files and the FAISS index remain in local project folders. However, retrieved excerpts and the question are sent to Google's Gemini service when generating an answer. Do not use sensitive documents unless that data transfer is acceptable under your policies and Google's current terms.

When processing, the app indexes all supported files currently in `documents/`, not just the files selected in that upload action. A file with the same name but different contents is saved with a hash suffix rather than overwriting the existing upload. To remove a document, remove its local file and process the remaining files again.

The persisted index consists of `vectorstore/index.faiss` and `vectorstore/documents.json`. Both files are required to load the saved index. The JSON mapping preserves document text and metadata alongside the FAISS rows.

## Configuration

The sidebar exposes:

- **Results to retrieve (`top_k`)**: number of hybrid retrieval results passed onward.
- **Chunk size / overlap**: controls how loaded text is divided before indexing. Overlap must be smaller than chunk size.
- **Enable BGE reranking**: optionally reranks the hybrid results. The model name can be changed in the UI.

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`. The default BGE reranker is `BAAI/bge-reranker-base`. These models are configured in `src/embeddings.py` and `src/reranking.py`.

## Tests

Run the full offline test suite:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

The suite covers document loading, chunking, FAISS persistence, hybrid retrieval/RRF, reranker fallback, Gemini configuration, the grounded RAG pipeline, evaluation, Streamlit rendering, and an end-to-end offline flow. Tests use synthetic documents and fake embeddings/chat responses; they do not call Gemini or download Hugging Face model weights.

The end-to-end test checks the local loader → chunker → FAISS save/load → hybrid retriever → answer pipeline without sending data outside the machine.

## Evaluation and interaction logs

`src/evaluation.py` includes Precision@K, Recall@K, MRR, and optional NDCG@K. Retrieval metrics measure ranking quality; they do not prove an answer is factually correct. Use `create_answer_review` to record separate human judgments of factuality and grounding.

Successful app answers are appended to `logs/rag_interactions.jsonl`. The logger records the query, source filenames, answer, and reranking status, but not retrieved document text. Common secret and personal-data patterns are redacted; this is best-effort, not a guarantee. Review the log before sharing it.

## Troubleshooting

- **Missing `GOOGLE_API_KEY`**: create `.env` from `.env.example` and add a valid key.
- **Model download fails**: check internet access and available disk space, then retry. Document processing needs the embedding model; BGE downloads only when enabled.
- **Chunk overlap error**: set overlap to a number smaller than chunk size.
- **Document load error**: check that the PDF has extractable text or that the TXT file is UTF-8 encoded and non-empty.
- **Saved index cannot be loaded**: ensure both FAISS files exist and that the configured embedding model matches the model used to build the index. Reprocess the documents to rebuild it.
- **Gemini request fails**: check the API key, selected model name, quota, network access, and Google's current model availability.
