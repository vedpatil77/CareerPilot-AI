import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from groq import APIError

import day6


class FakeIndex:
    def __init__(self, dimension):
        self.d = dimension
        self.vectors = []

    @property
    def ntotal(self):
        return len(self.vectors)

    def add(self, vectors):
        self.vectors.extend([list(map(float, row)) for row in vectors])

    def reconstruct(self, row_index):
        return list(self.vectors[row_index])

    def search(self, queries, count):
        scores_by_query = []
        indices_by_query = []
        for query in queries:
            ranked = []
            for index, vector in enumerate(self.vectors):
                score = sum(float(a) * float(b) for a, b in zip(query, vector))
                ranked.append((score, index))
            ranked.sort(reverse=True)
            selected = ranked[:count]
            scores_by_query.append([item[0] for item in selected])
            indices_by_query.append([item[1] for item in selected])
        return scores_by_query, indices_by_query


class FakeFaiss:
    @staticmethod
    def IndexFlatIP(dimension):
        return FakeIndex(dimension)

    @staticmethod
    def write_index(index, path):
        Path(path).write_text(
            json.dumps({"dimension": index.d, "vectors": index.vectors}),
            encoding="utf-8",
        )

    @staticmethod
    def read_index(path):
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
        index = FakeIndex(stored["dimension"])
        index.add(stored["vectors"])
        return index


class FakeNumpy:
    float32 = "float32"

    @staticmethod
    def ascontiguousarray(vectors, dtype=None):
        return vectors


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lowered = text.casefold()
            if "python" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "remote" in lowered or "location" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


class DocumentIngestionTests(unittest.TestCase):
    def test_load_text_and_markdown_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "career.txt"
            markdown_path = Path(directory) / "career.md"
            text_path.write_text("Python career guide", encoding="utf-8")
            markdown_path.write_text("# Remote careers", encoding="utf-8")

            self.assertEqual(day6.load_document(text_path), "Python career guide")
            self.assertEqual(day6.load_document(markdown_path), "# Remote careers")

    def test_unsupported_and_invalid_utf8_documents_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            binary_path = Path(directory) / "resume.pdf"
            invalid_path = Path(directory) / "invalid.txt"
            binary_path.write_bytes(b"not a supported document")
            invalid_path.write_bytes(b"\xff")

            with self.assertRaises(ValueError):
                day6.load_document(binary_path)
            with self.assertRaises(ValueError):
                day6.load_document(invalid_path)

    def test_chunking_respects_overlap_and_empty_text(self):
        chunks = day6.chunk_text(
            "one two three four five six",
            chunk_size=4,
            overlap=1,
        )

        self.assertEqual(chunks, ["one two three four", "four five six"])
        self.assertEqual(day6.chunk_text(" \n\t "), [])

    def test_invalid_chunk_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            day6.chunk_text("words", chunk_size=0)
        with self.assertRaises(ValueError):
            day6.chunk_text("words", chunk_size=2, overlap=2)


class EmbeddingTests(unittest.TestCase):
    def test_embeddings_are_local_and_empty_input_is_safe(self):
        model = Mock()
        model.encode.return_value = [[1.0, 0.0]]
        embedder = day6.LocalSentenceEmbedder(model=model)

        result = embedder.encode(["python career"])

        self.assertEqual(result, [[1.0, 0.0]])
        model.encode.assert_called_once_with(
            ["python career"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.assertEqual(embedder.encode([]), [])
        self.assertEqual(model.encode.call_count, 1)


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.index_dir = Path(self.temporary_directory.name) / "index"
        self.embedder = FakeEmbedder()
        self.store = day6.FaissDocumentStore(
            index_dir=self.index_dir,
            embedder=self.embedder,
            faiss_module=FakeFaiss,
            numpy_module=FakeNumpy,
            chunk_size=10,
            chunk_overlap=2,
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_add_and_retrieve_chunks_preserves_source_metadata(self):
        document = Path(self.temporary_directory.name) / "career.txt"
        document.write_text("Python skills help career growth.", encoding="utf-8")

        result = self.store.add_documents(document)
        matches = self.store.search("Python jobs")

        self.assertEqual(result["added"], 1)
        self.assertEqual(self.store.index.ntotal, 1)
        self.assertEqual(matches[0]["source"], "career.txt")
        self.assertEqual(matches[0]["chunk_index"], 0)
        self.assertGreater(matches[0]["score"], 0.9)
        self.assertIn("Python skills", matches[0]["text"])

    def test_empty_document_is_recorded_without_embedding_or_index(self):
        document = Path(self.temporary_directory.name) / "empty.md"
        document.write_text(" \n ", encoding="utf-8")

        result = self.store.add_documents(document)

        self.assertEqual(result["empty"], 1)
        self.assertEqual(result["added"], 1)
        self.assertIsNone(self.store.index)
        self.assertEqual(self.embedder.calls, [])
        self.assertEqual(self.store.search("career"), [])

    def test_empty_index_and_irrelevant_question_return_no_matches(self):
        self.assertEqual(self.store.search("career"), [])

        document = Path(self.temporary_directory.name) / "python.txt"
        document.write_text("Python engineering", encoding="utf-8")
        self.store.add_documents(document)

        self.assertEqual(self.store.search("unrelated location", min_score=0.25), [])

    def test_unchanged_files_are_skipped_without_reembedding(self):
        document = Path(self.temporary_directory.name) / "guide.txt"
        document.write_text("Python career guide", encoding="utf-8")

        first = self.store.add_documents(document)
        call_count = len(self.embedder.calls)
        second = self.store.add_documents(document)

        self.assertEqual(first["added"], 1)
        self.assertEqual(second["skipped"], 1)
        self.assertEqual(len(self.embedder.calls), call_count)
        self.assertEqual(self.store.index.ntotal, 1)

    def test_new_documents_append_to_existing_index(self):
        first = Path(self.temporary_directory.name) / "first.txt"
        second = Path(self.temporary_directory.name) / "second.md"
        first.write_text("Python career", encoding="utf-8")
        second.write_text("Remote location", encoding="utf-8")

        self.store.add_documents(first)
        original_index = self.store.index
        self.store.add_documents(second)

        self.assertIs(self.store.index, original_index)
        self.assertEqual(self.store.index.ntotal, 2)
        self.assertEqual(len(self.embedder.calls), 2)

    def test_index_and_metadata_load_from_disk(self):
        document = Path(self.temporary_directory.name) / "career.md"
        document.write_text("Python career guide", encoding="utf-8")
        self.store.add_documents(document)

        loaded = day6.FaissDocumentStore(
            index_dir=self.index_dir,
            embedder=self.embedder,
            faiss_module=FakeFaiss,
            numpy_module=FakeNumpy,
        )

        matches = loaded.search("Python career")
        self.assertIsNone(loaded.load_warning)
        self.assertEqual(matches[0]["source"], "career.md")
        self.assertEqual(loaded.index.ntotal, 1)

    def test_changed_document_replaces_chunks_without_reembedding_others(self):
        first = Path(self.temporary_directory.name) / "first.txt"
        second = Path(self.temporary_directory.name) / "second.txt"
        first.write_text("Python first guide", encoding="utf-8")
        second.write_text("Python second guide", encoding="utf-8")
        self.store.add_documents(first)
        self.store.add_documents(second)
        existing_calls = len(self.embedder.calls)

        first.write_text("Remote first guide", encoding="utf-8")
        result = self.store.add_documents(first)

        self.assertEqual(result["updated"], 1)
        self.assertEqual(self.store.index.ntotal, 2)
        self.assertEqual(len(self.embedder.calls), existing_calls + 1)
        self.assertEqual(
            [record["source"] for record in self.store.documents],
            ["second.txt", "first.txt"],
        )


class RagGenerationTests(unittest.TestCase):
    def test_rag_answer_sends_retrieved_context_and_includes_source(self):
        client = SimpleNamespace()
        client.chat = SimpleNamespace()
        client.chat.completions = SimpleNamespace()
        client.chat.completions.create = Mock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Python is listed as a required skill."
                        )
                    )
                ]
            )
        )
        chunks = [
            {
                "source": "career-guide.md",
                "chunk_index": 0,
                "score": 0.82,
                "text": "Python is a required skill for this role.",
            }
        ]

        answer = day6.generate_rag_answer(
            client,
            "Which skill is required?",
            chunks,
        )

        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], day6.MODEL)
        self.assertIn("career-guide.md", request["messages"][1]["content"])
        self.assertIn("Python is a required skill", request["messages"][1]["content"])
        self.assertIn("career-guide.md", answer)

    def test_rag_without_retrieval_clearly_reports_missing_context(self):
        client = Mock()

        answer = day6.generate_rag_answer(client, "What is the role?", [])

        self.assertIn("couldn't find relevant information", answer)
        client.chat.completions.create.assert_not_called()

    def test_rag_api_errors_are_reported(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1")
        client = SimpleNamespace()
        client.chat = SimpleNamespace()
        client.chat.completions = SimpleNamespace()
        client.chat.completions.create = Mock(
            side_effect=APIError("test generation failure", request, body=None)
        )

        answer = day6.generate_rag_answer(
            client,
            "Question",
            [
                {
                    "source": "source.txt",
                    "chunk_index": 0,
                    "score": 0.7,
                    "text": "Context text",
                }
            ],
        )

        self.assertIn("Groq API error", answer)


if __name__ == "__main__":
    unittest.main()
