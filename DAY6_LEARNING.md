# Day 6: Local Retrieval-Augmented Generation (RAG)

Day 6 adds a separate local document search and answer-generation workflow.
It reads text and Markdown files, creates embeddings locally with
Sentence Transformers, searches vectors with FAISS, then sends retrieved
passages and a question to the existing Groq model.

## What RAG is and why use it?

Retrieval-Augmented Generation (RAG) first retrieves relevant information from
a known collection, then gives that information to a language model as
context. This helps answer questions about local material without asking the
model to rely only on its training data. RAG does not guarantee correctness:
the answer still needs to be grounded in and checked against the retrieved
passages.

## Embeddings and FAISS

An embedding is a list of numbers representing the semantic content of text.
Sentence Transformers runs `all-MiniLM-L6-v2` locally to produce normalized
vectors for document chunks and user questions.

FAISS is a free vector-search library. Day 6 uses a flat inner-product index;
because vectors are normalized, inner product behaves like cosine similarity.
The index is saved locally, while source names, chunk text, hashes, and chunk
positions are stored in a separate JSON metadata file.

The embedding model may be downloaded the first time it is used. It runs on
the local machine afterward. No external embedding API is used.

## Ingestion and retrieval flow

1. Select a `.txt` or `.md` file, or a directory containing those files.
2. Read text as UTF-8 and split it into overlapping word-count chunks.
3. Keep the source filename, chunk number, total chunk count, and file hash
   with each chunk.
4. Skip files whose content hash was already indexed.
5. Embed only new or changed chunks and add new vectors to FAISS. When a file
   changes, its old vectors are removed from the rebuilt index by copying
   their existing vectors; unchanged documents are not re-embedded.
6. Embed the question locally and retrieve the closest chunks with similarity
   scores. Matches below the relevance threshold are omitted.
7. Send retrieved passages and the question to Groq with instructions not to
   invent facts.
8. Include the source filenames in the answer.

## Architecture

```mermaid
flowchart TD
    D[Local TXT/Markdown files] --> L[Read and chunk with source metadata]
    L --> E[Local Sentence Transformer embeddings]
    E --> F[FAISS index plus local JSON metadata]
    Q[User question] --> QE[Local question embedding]
    QE --> F
    F --> R[Relevant chunks, scores, and source filenames]
    R --> G[Groq with grounded-answer instructions]
    G --> A[Answer with source filenames]
```

## Important functions and classes

- `load_document(path)`: reads one supported UTF-8 text or Markdown file.
- `chunk_text(text, chunk_size, overlap)`: splits text into overlapping
  chunks and safely returns no chunks for empty text.
- `LocalSentenceEmbedder`: wraps the local
  `sentence-transformers/all-MiniLM-L6-v2` model.
- `FaissDocumentStore.add_documents(path)`: indexes a file or recursively
  scans a directory, skips unchanged files, and persists vectors/metadata.
- `FaissDocumentStore.search(question, top_k, min_score)`: retrieves relevant
  chunks with source metadata and cosine-like relevance scores.
- `generate_rag_answer(client, question, retrieved_chunks)`: calls Groq with
  retrieved context and explicitly handles missing evidence and source labels.
- `answer_question(store, client, question)`: connects retrieval and answer
  generation.
- `main()`: supports `add`, `ask`, and an interactive terminal mode.

## Run the demo

Install dependencies into the active Python environment:

```powershell
python -m pip install -r requirements.txt
```

Set `GROQ_API_KEY` in the project `.env` file. Add a document or directory:

```powershell
python day6.py add path\to\career-notes.md
python day6.py add path\to\career-documents
```

Ask a question:

```powershell
python day6.py ask "What skills are mentioned in my career notes?"
```

Or start interactive mode:

```powershell
python day6.py
```

In interactive mode, use `/add PATH` to index files and `/exit` to leave.
Vectors and metadata are stored under `.careerpilot_rag/` by default; pass
`--index-dir PATH` before the command to choose a different local directory.
The index directory is ignored by Git so document contents are not
accidentally committed.

## Tests

Run all Day 6 tests:

```powershell
python -m pytest -q test_day6.py
```

Tests use a small fake embedder and fake FAISS index. They do not download the
embedding model, require FAISS/Sentence Transformers to be installed, or make
real Groq API requests.

## Privacy and limitations

- Embeddings are generated locally, but retrieved document passages and the
  question are sent to Groq to generate an answer. Do not index or query
  sensitive documents unless you are comfortable sending retrieved excerpts
  to the configured Groq API.
- The default chunking strategy is word-count based, not layout-aware. It
  does not parse PDFs, Word documents, tables, or images.
- Similarity thresholds are approximate and may omit useful information or
  include irrelevant chunks.
- A flat FAISS index searches all vectors and can become slower for very large
  collections.
- Local index files are not encrypted. Keep `.careerpilot_rag/` private.
- RAG answers can still be incomplete or incorrect; check the cited sources.
