import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from groq import APIError

import day4


def make_tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def make_response(content=None, tool_calls=None):
    payload = {"role": "assistant", "content": content}
    if tool_calls:
        payload["tool_calls"] = tool_calls

    assistant_message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
        model_dump=Mock(return_value=payload),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=assistant_message)]
    )


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.memory_path = Path(self.temporary_directory.name) / "memory.json"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_create_new_session(self):
        store = day4.ConversationStore(self.memory_path)

        session_id = store.create_session()

        self.assertEqual(str(day4.uuid.UUID(session_id)), session_id)
        self.assertEqual(store.get_messages(session_id), [])
        self.assertTrue(self.memory_path.exists())

    def test_load_existing_session_and_keep_sessions_isolated(self):
        store = day4.ConversationStore(self.memory_path)
        first_id = store.create_session()
        second_id = store.create_session()
        store.save_messages(
            first_id,
            [
                {"role": "user", "content": "First session"},
                {"role": "assistant", "content": "First answer"},
            ],
        )
        store.save_messages(
            second_id,
            [
                {"role": "user", "content": "Second session"},
                {"role": "assistant", "content": "Second answer"},
            ],
        )

        loaded_store = day4.ConversationStore(self.memory_path)

        self.assertEqual(
            loaded_store.get_messages(first_id)[0]["content"],
            "First session",
        )
        self.assertEqual(
            loaded_store.get_messages(second_id)[0]["content"],
            "Second session",
        )
        self.assertNotEqual(
            loaded_store.get_messages(first_id),
            loaded_store.get_messages(second_id),
        )

    def test_missing_and_malformed_memory_files(self):
        missing_store = day4.ConversationStore(self.memory_path)
        self.assertEqual(missing_store.sessions, {})
        self.assertIsNone(missing_store.load_warning)

        self.memory_path.write_text("{invalid json", encoding="utf-8")
        malformed_store = day4.ConversationStore(self.memory_path)
        self.assertEqual(malformed_store.sessions, {})
        self.assertIsNotNone(malformed_store.load_warning)

        self.memory_path.write_bytes(b"\xff")
        invalid_encoding_store = day4.ConversationStore(self.memory_path)
        self.assertEqual(invalid_encoding_store.sessions, {})
        self.assertIsNotNone(invalid_encoding_store.load_warning)

    def test_saves_and_loads_tool_calls_with_matching_results(self):
        store = day4.ConversationStore(self.memory_path)
        session_id = store.create_session()
        messages = [
            {"role": "user", "content": "Find Python jobs"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    make_tool_call(
                        "call-search-1",
                        "search_jobs",
                        '{"skill":"Python","role":""}',
                    )
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-search-1",
                "name": "search_jobs",
                "content": '[{"job_id":"JOB-001"}]',
            },
            {"role": "assistant", "content": "I found a matching job."},
        ]

        store.save_messages(session_id, messages)
        loaded_store = day4.ConversationStore(self.memory_path)
        loaded_messages = loaded_store.get_messages(session_id)

        self.assertEqual(loaded_messages, messages)
        call_id = loaded_messages[1]["tool_calls"][0]["id"]
        self.assertEqual(loaded_messages[2]["tool_call_id"], call_id)
        self.assertNotIn("system", [message["role"] for message in loaded_messages])

    def test_memory_redacts_common_secrets(self):
        store = day4.ConversationStore(self.memory_path)
        session_id = store.create_session()
        secret = "gsk" + "_" + "123456789012345678901234567890"

        store.save_messages(
            session_id,
            [
                {
                    "role": "user",
                    "content": "My GROQ_API_KEY=" + secret,
                },
                {"role": "assistant", "content": "Received."},
            ],
        )

        saved_text = self.memory_path.read_text(encoding="utf-8")
        self.assertNotIn(secret, saved_text)
        self.assertIn("[REDACTED]", saved_text)

    def test_trimming_keeps_tool_call_sequences_complete(self):
        tool_turn = [
            {"role": "user", "content": "Find and compare Python jobs"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    make_tool_call(
                        "call-search",
                        "search_jobs",
                        '{"skill":"Python","role":""}',
                    )
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-search",
                "name": "search_jobs",
                "content": "[]",
            },
            {"role": "assistant", "content": "No jobs matched."},
        ]

        trimmed = day4.trim_history(tool_turn, max_messages=2)

        self.assertEqual(len(trimmed), 4)
        self.assertEqual(trimmed[1]["tool_calls"][0]["id"], "call-search")
        self.assertEqual(trimmed[2]["tool_call_id"], "call-search")

    def test_trimming_drops_incomplete_tool_sequences(self):
        messages = [
            {"role": "user", "content": "Old completed turn"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "Incomplete turn"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    make_tool_call("call-pending", "search_jobs", "{}")
                ],
            },
        ]

        trimmed = day4.trim_history(messages, max_messages=10)

        self.assertEqual(
            [message["content"] for message in trimmed],
            ["Old completed turn", "Old answer"],
        )


class MemoryAgentTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = day4.ConversationStore(
            Path(self.temporary_directory.name) / "memory.json"
        )
        self.session_id = self.store.create_session()
        self.client = SimpleNamespace()
        self.client.chat = SimpleNamespace()
        self.client.chat.completions = SimpleNamespace()
        self.client.chat.completions.create = Mock()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def run_with_responses(self, responses, query="Find remote jobs.", **kwargs):
        self.client.chat.completions.create.side_effect = responses
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("day4.Groq", return_value=self.client):
                return day4.run_agent(
                    self.store,
                    self.session_id,
                    query,
                    **kwargs
                )

    def test_follow_up_request_uses_previous_session_history(self):
        self.run_with_responses(
            [make_response(content="JOB-002 is remote.")],
            query="Find remote jobs.",
        )
        self.client.chat.completions.create.reset_mock()
        self.run_with_responses(
            [make_response(content="JOB-002 matches two of three skills.")],
            query="Which one matches my skills better?",
        )

        sent_messages = self.client.chat.completions.create.call_args.kwargs[
            "messages"
        ]

        self.assertEqual(sent_messages[0]["role"], "system")
        self.assertEqual(
            [message["role"] for message in self.store.get_messages(self.session_id)],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(sent_messages[1]["content"], "Find remote jobs.")
        self.assertEqual(sent_messages[2]["content"], "JOB-002 is remote.")
        self.assertEqual(
            sent_messages[3]["content"],
            "Which one matches my skills better?",
        )

    def test_tool_calls_and_results_are_kept_with_matching_ids(self):
        responses = [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "call-profile",
                        "get_candidate_profile",
                        "{}",
                    )
                ]
            ),
            make_response(content="Here is your candidate profile."),
        ]

        answer, requested_tools = self.run_with_responses(responses)

        self.assertEqual(answer, "Here is your candidate profile.")
        self.assertEqual(requested_tools, ["get_candidate_profile"])
        messages = self.store.get_messages(self.session_id)
        assistant_call = next(
            message
            for message in messages
            if message["role"] == "assistant" and message.get("tool_calls")
        )
        tool_result = next(
            message for message in messages if message["role"] == "tool"
        )
        self.assertEqual(
            assistant_call["tool_calls"][0]["id"],
            tool_result["tool_call_id"],
        )
        self.assertIn("education", json.loads(tool_result["content"]))

    def test_context_limit_is_applied_to_model_request_and_saved_history(self):
        self.store.save_messages(
            self.session_id,
            [
                {"role": "user", "content": "Older question"},
                {"role": "assistant", "content": "Older answer"},
                {"role": "user", "content": "Newer question"},
                {"role": "assistant", "content": "Newer answer"},
            ],
        )
        self.run_with_responses(
            [make_response(content="Current answer.")],
            query="Current question",
            max_messages=2,
        )

        sent_messages = self.client.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        self.assertEqual(
            [message["content"] for message in sent_messages[1:]],
            ["Newer question", "Newer answer", "Current question"],
        )
        self.assertEqual(
            [message["content"] for message in self.store.get_messages(self.session_id)],
            ["Current question", "Current answer."],
        )

    def test_api_error_does_not_persist_an_incomplete_turn(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1")

        answer, requested_tools = self.run_with_responses(
            [APIError("test API failure", request, body=None)]
        )

        self.assertIn("Groq API error", answer)
        self.assertEqual(requested_tools, [])
        self.assertEqual(self.store.get_messages(self.session_id), [])

    def test_malformed_response_does_not_persist_an_incomplete_turn(self):
        answer, requested_tools = self.run_with_responses(
            [SimpleNamespace(choices=[])]
        )

        self.assertIn("malformed response", answer)
        self.assertEqual(requested_tools, [])
        self.assertEqual(self.store.get_messages(self.session_id), [])

    def test_malformed_message_shape_is_handled(self):
        malformed_message = SimpleNamespace(
            model_dump=Mock(return_value={"role": [], "content": "bad"})
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=malformed_message)]
        )

        answer, requested_tools = self.run_with_responses([response])

        self.assertIn("malformed response", answer)
        self.assertEqual(requested_tools, [])
        self.assertEqual(self.store.get_messages(self.session_id), [])

    def test_invalid_session_and_user_input(self):
        answer, tools = day4.run_agent(
            self.store,
            "not-a-uuid",
            "Hello",
        )
        self.assertIn("Invalid session", answer)
        self.assertEqual(tools, [])

        answer, tools = day4.run_agent(
            self.store,
            self.session_id,
            "   ",
        )
        self.assertIn("non-empty", answer)
        self.assertEqual(tools, [])

        with self.assertRaises(ValueError):
            self.store.get_messages("not-a-uuid")
        with self.assertRaises(KeyError):
            self.store.get_messages("00000000-0000-0000-0000-000000000000")


class ConversationCliTests(unittest.TestCase):
    def test_starts_and_resumes_sessions_then_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            memory_path = Path(directory) / "memory.json"
            output = io.StringIO()
            with patch("builtins.input", return_value="/exit"):
                with redirect_stdout(output):
                    result = day4.main(
                        ["--memory-file", str(memory_path)]
                    )

            self.assertEqual(result, 0)
            new_session_id = next(
                line.split(": ", 1)[1]
                for line in output.getvalue().splitlines()
                if line.startswith("Session ID: ")
            )

            resumed_output = io.StringIO()
            with patch("builtins.input", return_value="/exit"):
                with redirect_stdout(resumed_output):
                    result = day4.main(
                        [
                            "--session-id",
                            new_session_id,
                            "--memory-file",
                            str(memory_path),
                        ]
                    )

            self.assertEqual(result, 0)
            self.assertIn("Session ID: " + new_session_id, resumed_output.getvalue())

    def test_invalid_session_id_does_not_start_a_new_session(self):
        with tempfile.TemporaryDirectory() as directory:
            memory_path = Path(directory) / "memory.json"
            error_output = io.StringIO()
            with redirect_stderr(error_output):
                result = day4.main(
                    [
                        "--session-id",
                        "",
                        "--memory-file",
                        str(memory_path),
                    ]
                )

        self.assertEqual(result, 1)
        self.assertIn("Could not start conversation", error_output.getvalue())
        self.assertFalse(memory_path.exists())


if __name__ == "__main__":
    unittest.main()
