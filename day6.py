import argparse
import hashlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

import day2

load_dotenv()

MODEL = day2.MODEL
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = Path(__file__).resolve().with_name(".careerpilot_rag")
DEFAULT_CHUNK_SIZE = 180
DEFAULT_CHUNK_OVERLAP = 30
DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.25
RAG_SYSTEM_PROMPT = """You are CareerPilot AI, answering questions using
retrieved local career documents. Use only facts supported by the provided
context. If the context does not contain the answer, clearly say that the
indexed documents do not provide enough information. Do not invent details.
Mention the source filenames for the information you use."""


def _vector_dependencies():
    try:
        import faiss
        import numpy
    except ImportError as error:
        raise RuntimeError(
            "RAG indexing requires faiss-cpu and numpy. "
            "Install project dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from error
    return faiss, numpy


class LocalSentenceEmbedder:
    """Generate embeddings locally with the configured Sentence Transformer."""

    def __init__(self, model_name=EMBEDDING_MODEL, model=None):
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "Local embeddings require sentence-transformers. "
                    "Install project dependencies with: "
                    "python -m pip install -r requirements.txt"
                ) from error
            model = SentenceTransformer(model_name)
        self.model = model

    def encode(self, texts):
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors


def load_document(path):
    """Read one UTF-8 TXT or Markdown document and return its text."""
    document_path = Path(path)
    if document_path.suffix.casefold() not in {".txt", ".md"}:
        raise ValueError("Only .txt and .md documents are supported.")
    try:
        return document_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            "Document is not valid UTF-8: {}".format(document_path.name)
        ) from error


def chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_CHUNK_OVERLAP):
    """Split text into word-count chunks with a configurable overlap."""
    if not isinstance(text, str):
        raise ValueError("Document text must be a string.")
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer.")
    if (
        not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError("overlap must be between zero and chunk_size - 1.")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def _as_rows(vectors, numpy_module=None):
    if numpy_module is not None:
        return numpy_module.ascontiguousarray(vectors, dtype=numpy_module.float32)
    return vectors


class FaissDocumentStore:
    """Persist FAISS vectors and matching source/chunk metadata locally."""

    def __init__(
        self,
        index_dir=DEFAULT_INDEX_DIR,
        embedder=None,
        faiss_module=None,
        numpy_module=None,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    ):
        self.index_dir = Path(index_dir)
        self.metadata_path = self.index_dir / "metadata.json"
        self.embedder = embedder or LocalSentenceEmbedder()
        self.faiss = faiss_module
        self.numpy = numpy_module
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index = None
        self.index_file = None
        self.dimension = None
        self.documents = []
        self.files = {}
        self.load_warning = None
        self._load()

    def _get_vector_dependencies(self):
        if self.faiss is None or self.numpy is None:
            faiss_module, numpy_module = _vector_dependencies()
            self.faiss = self.faiss or faiss_module
            self.numpy = self.numpy or numpy_module
        return self.faiss, self.numpy

    def _load(self):
        if not self.metadata_path.exists():
            return
        try:
            metadata = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
            if (
                not isinstance(metadata, dict)
                or metadata.get("version") != 1
                or not isinstance(metadata.get("documents"), list)
                or not isinstance(metadata.get("files"), dict)
            ):
                raise ValueError("Unsupported or malformed RAG metadata.")

            dimension = metadata.get("dimension")
            index_name = metadata.get("index_file")
            documents = metadata["documents"]
            if not isinstance(dimension, int) or dimension < 1:
                if documents or index_name is not None:
                    raise ValueError("RAG metadata has an invalid vector dimension.")
                dimension = None

            if index_name is not None:
                if (
                    not isinstance(index_name, str)
                    or Path(index_name).name != index_name
                    or not index_name.startswith("vectors-")
                    or not index_name.endswith(".faiss")
                ):
                    raise ValueError("RAG metadata has an invalid index filename.")
                faiss_module, _ = self._get_vector_dependencies()
                loaded_index = faiss_module.read_index(
                    str(self.index_dir / index_name)
                )
                if loaded_index.ntotal != len(documents):
                    raise ValueError(
                        "FAISS vector count does not match document metadata."
                    )
                if loaded_index.d != dimension:
                    raise ValueError(
                        "FAISS vector dimension does not match metadata."
                    )
                self.index = loaded_index
                self.index_file = index_name

            if documents and self.index is None:
                raise ValueError("RAG metadata lists chunks but no FAISS index.")
            if self.index is not None and not documents:
                raise ValueError("FAISS index exists without document metadata.")

            for record in documents:
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("source"), str)
                    or not isinstance(record.get("text"), str)
                    or not isinstance(record.get("chunk_index"), int)
                ):
                    raise ValueError("RAG metadata contains an invalid chunk.")

            self.documents = documents
            self.files = metadata["files"]
            self.dimension = dimension
        except (OSError, UnicodeError, json.JSONDecodeError, RuntimeError, ValueError) as error:
            self.load_warning = "Could not load local RAG index: {}".format(error)
            self.index = None
            self.index_file = None
            self.dimension = None
            self.documents = []
            self.files = {}

    def _make_index(self, dimension):
        faiss_module, _ = self._get_vector_dependencies()
        return faiss_module.IndexFlatIP(dimension)

    def _write_json_atomically(self, path, data):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(path.parent),
                prefix=path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as output_file:
                temporary_path = Path(output_file.name)
                json.dump(data, output_file, ensure_ascii=False, indent=2)
                output_file.flush()
                os.fsync(output_file.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def _persist(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        new_index_file = None
        if self.index is not None:
            faiss_module, _ = self._get_vector_dependencies()
            new_index_file = "vectors-{}.faiss".format(uuid.uuid4().hex)
            index_path = self.index_dir / new_index_file
            faiss_module.write_index(self.index, str(index_path))

        metadata = {
            "version": 1,
            "embedding_model": EMBEDDING_MODEL,
            "dimension": self.dimension,
            "index_file": new_index_file,
            "files": self.files,
            "documents": self.documents,
        }
        try:
            self._write_json_atomically(self.metadata_path, metadata)
        except OSError:
            if new_index_file:
                (self.index_dir / new_index_file).unlink(missing_ok=True)
            raise

        old_index_file = self.index_file
        self.index_file = new_index_file
        if (
            old_index_file
            and old_index_file != new_index_file
            and Path(old_index_file).name == old_index_file
        ):
            try:
                (self.index_dir / old_index_file).unlink(missing_ok=True)
            except OSError:
                pass

    def _source_files(self, path):
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError("Document path does not exist: {}".format(root))
        if root.is_file():
            if root.suffix.casefold() not in {".txt", ".md"}:
                raise ValueError("Only .txt and .md documents are supported.")
            return [(root, root.name)]
        if not root.is_dir():
            raise ValueError("Document path must be a file or directory.")

        files = []
        for candidate in sorted(root.rglob("*")):
            if candidate.is_file() and candidate.suffix.casefold() in {".txt", ".md"}:
                files.append((candidate, candidate.relative_to(root).as_posix()))
        return files

    def add_documents(self, path):
        """Index new or changed TXT/Markdown files without re-embedding unchanged files."""
        file_paths = self._source_files(path)
        if not file_paths:
            return {"added": 0, "updated": 0, "skipped": 0, "empty": 0}

        pending_files = []
        skipped = 0
        empty_count = 0
        for file_path, source in file_paths:
            raw_bytes = file_path.read_bytes()
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    "Document is not valid UTF-8: {}".format(source)
                ) from error
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            previous = self.files.get(source)
            if isinstance(previous, dict) and previous.get("sha256") == file_hash:
                skipped += 1
                continue
            chunks = chunk_text(
                text,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            if not chunks:
                empty_count += 1
            pending_files.append((source, file_hash, chunks))

        if not pending_files:
            return {
                "added": 0,
                "updated": 0,
                "skipped": skipped,
                "empty": empty_count,
            }

        replacements = {source for source, _, _ in pending_files}
        changed_existing = replacements.intersection(self.files)
        new_records = []
        new_vectors = []
        for source, file_hash, chunks in pending_files:
            if chunks:
                vectors = self.embedder.encode(chunks)
                if len(vectors) != len(chunks):
                    raise ValueError("Embedding count does not match chunk count.")
                if self.dimension is None:
                    self.dimension = len(vectors[0])
                for chunk_index, (chunk, vector) in enumerate(zip(chunks, vectors)):
                    if len(vector) != self.dimension:
                        raise ValueError("Embedding dimension does not match the index.")
                    new_records.append(
                        {
                            "source": source,
                            "chunk_index": chunk_index,
                            "chunk_count": len(chunks),
                            "text": chunk,
                            "file_sha256": file_hash,
                        }
                    )
                    new_vectors.append(vector)
            self.files[source] = {
                "sha256": file_hash,
                "chunk_count": len(chunks),
            }

        if changed_existing:
            retained_records = []
            retained_vectors = []
            if self.index is not None:
                for row_index, record in enumerate(self.documents):
                    if record["source"] not in changed_existing:
                        retained_records.append(record)
                        retained_vectors.append(
                            list(self.index.reconstruct(row_index))
                        )

            self.documents = retained_records + new_records
            all_vectors = retained_vectors + new_vectors
            if all_vectors:
                self.index = self._make_index(self.dimension)
                self.index.add(_as_rows(all_vectors, self.numpy))
            else:
                self.index = None
                self.dimension = None
        else:
            self.documents.extend(new_records)
            if new_vectors:
                if self.index is None:
                    self.index = self._make_index(self.dimension)
                self.index.add(_as_rows(new_vectors, self.numpy))

        self._persist()
        return {
            "added": sum(1 for source, _, _ in pending_files if source not in changed_existing),
            "updated": len(changed_existing),
            "skipped": skipped,
            "empty": empty_count,
        }

    def search(self, question, top_k=DEFAULT_TOP_K, min_score=DEFAULT_MIN_SCORE):
        """Return the most similar chunks with source and cosine score."""
        if not isinstance(question, str) or not question.strip():
            return []
        if self.index is None or not self.documents:
            return []
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(min_score, (int, float)):
            raise ValueError("min_score must be numeric.")

        vectors = self.embedder.encode([question.strip()])
        if len(vectors) != 1 or len(vectors[0]) != self.dimension:
            raise ValueError("Question embedding dimension does not match the index.")

        _, numpy_module = self._get_vector_dependencies()
        scores, indices = self.index.search(
            _as_rows(vectors, numpy_module),
            min(top_k, len(self.documents)),
        )

        results = []
        for score, index in zip(scores[0], indices[0]):
            row_index = int(index)
            similarity = float(score)
            if row_index < 0 or similarity < min_score:
                continue
            record = self.documents[row_index]
            results.append(
                {
                    "source": record["source"],
                    "chunk_index": record["chunk_index"],
                    "score": similarity,
                    "text": record["text"],
                }
            )
        return results


def generate_rag_answer(client, question, retrieved_chunks):
    """Generate a source-aware answer from retrieved local context."""
    if not isinstance(question, str) or not question.strip():
        return "Please enter a non-empty question."
    if not retrieved_chunks:
        return (
            "I couldn't find relevant information in the indexed documents "
            "to answer that question."
        )

    source_names = list(
        dict.fromkeys(
            chunk["source"]
            for chunk in retrieved_chunks
            if isinstance(chunk, dict) and isinstance(chunk.get("source"), str)
        )
    )
    context = "\n\n".join(
        "[Source: {} | chunk {} | similarity {:.3f}]\n{}".format(
            chunk["source"],
            chunk["chunk_index"],
            chunk["score"],
            chunk["text"],
        )
        for chunk in retrieved_chunks
    )
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Question:\n{}\n\nRetrieved context:\n{}".format(
                        question.strip(),
                        context,
                    ),
                },
            ],
        )
    except APIError as error:
        return "Groq API error while generating the RAG answer: {}".format(error)

    try:
        if not response.choices:
            return "Groq returned no answer choices."
        answer = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return "Groq returned a malformed answer."

    if not isinstance(answer, str) or not answer.strip():
        return "Groq returned an empty answer."

    answer = answer.strip()
    if source_names:
        source_line = "Sources: {}.".format(", ".join(source_names))
        if not all(name in answer for name in source_names):
            answer = "{}\n\n{}".format(answer, source_line)
    return answer


def answer_question(store, client, question, top_k=DEFAULT_TOP_K):
    """Retrieve relevant context and answer a question with Groq."""
    retrieved = store.search(question, top_k=top_k)
    return generate_rag_answer(client, question, retrieved), retrieved


def _create_store(index_dir):
    embedder = LocalSentenceEmbedder()
    return FaissDocumentStore(index_dir=index_dir, embedder=embedder)


def _run_cli_command(store, client, command, argument):
    if command == "add":
        result = store.add_documents(argument)
        print(
            "Indexed documents: added={added}, updated={updated}, "
            "skipped={skipped}, empty={empty}".format(**result)
        )
        return
    answer, retrieved = answer_question(store, client, argument)
    print(answer)
    if retrieved:
        print("\nRetrieved chunks:")
        for chunk in retrieved:
            print(
                "- {} (chunk {}, similarity {:.3f})".format(
                    chunk["source"],
                    chunk["chunk_index"],
                    chunk["score"],
                )
            )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="CareerPilot AI local document RAG demo."
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Local directory for FAISS vectors and document metadata.",
    )
    subparsers = parser.add_subparsers(dest="command")
    add_parser = subparsers.add_parser(
        "add",
        help="Add one TXT/Markdown document or recursively index a directory.",
    )
    add_parser.add_argument("path", type=Path)
    ask_parser = subparsers.add_parser("ask", help="Ask about indexed documents.")
    ask_parser.add_argument("question")
    args = parser.parse_args(argv)

    if not os.getenv("GROQ_API_KEY") and args.command != "add":
        print("GROQ_API_KEY is missing. Add it to your .env file.", file=sys.stderr)
        return 1

    try:
        store = _create_store(args.index_dir)
    except (RuntimeError, ValueError) as error:
        print("Could not initialize local RAG: {}".format(error), file=sys.stderr)
        return 1

    if store.load_warning:
        print("RAG index warning: {}".format(store.load_warning), file=sys.stderr)

    if args.command == "add":
        try:
            result = store.add_documents(args.path)
        except (OSError, RuntimeError, ValueError) as error:
            print("Could not index documents: {}".format(error), file=sys.stderr)
            return 1
        print(
            "Indexed documents: added={added}, updated={updated}, "
            "skipped={skipped}, empty={empty}".format(**result)
        )
        return 0

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    if args.command == "ask":
        _run_cli_command(store, client, "ask", args.question)
        return 0

    print("Local RAG ready. Use /add PATH to index documents or /exit to quit.")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nRAG session ended.")
            break
        if user_input.casefold() in {"/exit", "exit", "quit"}:
            print("RAG session ended.")
            break
        if user_input.casefold().startswith("/add "):
            path = Path(user_input[5:].strip().strip('"'))
            _run_cli_command(store, client, "add", path)
            continue
        if not user_input:
            print("Enter a question, /add PATH, or /exit.")
            continue
        _run_cli_command(store, client, "ask", user_input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
