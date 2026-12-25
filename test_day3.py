import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APIError

import day3


def make_response(tool_calls=None, content=None):
    class AssistantMessage:
        def __init__(self):
            self.tool_calls = tool_calls or []
            self.content = content

        def model_dump(self, exclude_none=True):
            payload = {"role": "assistant"}
            if self.tool_calls:
                payload["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in self.tool_calls
                ]
            if self.content is not None:
                payload["content"] = self.content
            return payload

    return SimpleNamespace(
        choices=[SimpleNamespace(message=AssistantMessage())]
    )


def make_tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class Day3ToolTests(unittest.TestCase):
    def test_search_jobs(self):
        results = day3.search_jobs(skill="python", role="machine learning")

        self.assertEqual([job["job_id"] for job in results], ["JOB-002"])

    def test_filter_jobs_by_location_including_remote(self):
        remote_jobs = day3.filter_jobs_by_location("remote")

        self.assertEqual(
            [job["job_id"] for job in remote_jobs],
            ["JOB-002", "JOB-005"],
        )
        self.assertEqual(len(day3.filter_jobs_by_location()), 5)

    def test_get_candidate_profile_returns_copy(self):
        profile = day3.get_candidate_profile()
        profile["skills"].append("Changed")

        self.assertNotIn("Changed", day3.get_candidate_profile()["skills"])
        self.assertIn("education", profile)
        self.assertIn("projects", profile)
        self.assertIn("career_goal", profile)

    def test_calculate_skill_match(self):
        result = day3.calculate_skill_match("JOB-001")

        self.assertEqual(result["matching_skills"], ["Python", "Machine Learning"])
        self.assertEqual(result["missing_skills"], ["LLMs"])
        self.assertEqual(result["match_percentage"], 67)

    def test_calculate_skill_match_with_no_required_skills(self):
        empty_skills_job = [
            {
                "job_id": "JOB-EMPTY",
                "title": "Sample Role",
                "company": "Sample Company",
                "location": "Remote",
                "skills": [],
            }
        ]
        with patch("day3.day2.get_all_jobs", return_value=empty_skills_job):
            result = day3.calculate_skill_match("JOB-EMPTY")

        self.assertEqual(result["matching_skills"], [])
        self.assertEqual(result["missing_skills"], [])
        self.assertEqual(result["match_percentage"], 0)

    def test_unknown_job_id_and_invalid_direct_arguments(self):
        self.assertIn("error", day3.calculate_skill_match("NO-SUCH-JOB"))
        with self.assertRaises(ValueError):
            day3.calculate_skill_match("")
        with self.assertRaises(ValueError):
            day3.search_jobs(skill=3)
        with self.assertRaises(ValueError):
            day3.filter_jobs_by_location(None)

    def test_execute_tool_validates_names_and_arguments(self):
        self.assertIn("error", day3.execute_tool("not_a_tool", "{}"))
        self.assertIn("error", day3.execute_tool("get_candidate_profile", "{"))
        self.assertIn("error", day3.execute_tool("get_candidate_profile", "[]"))
        self.assertIn(
            "error",
            day3.execute_tool("search_jobs", '{"unexpected": "value"}'),
        )
        self.assertIn(
            "error",
            day3.execute_tool("search_jobs", '{"skill": 3}'),
        )
        self.assertIn(
            "error",
            day3.execute_tool("search_jobs", {1: "invalid argument name"}),
        )
        self.assertIn(
            "error",
            day3.execute_tool("calculate_skill_match", "{}"),
        )
        self.assertIn(
            "error",
            day3.execute_tool(
                "calculate_skill_match",
                '{"job_id": "  "}',
            ),
        )
        self.assertIn(
            "error",
            day3.execute_tool(
                "calculate_skill_match",
                '{"job_id": "UNKNOWN"}',
            ),
        )


class Day3AgentTests(unittest.TestCase):
    def make_client(self, responses):
        client = SimpleNamespace()
        client.chat = SimpleNamespace()
        client.chat.completions = SimpleNamespace()
        client.chat.completions.create = unittest.mock.Mock(
            side_effect=responses
        )
        return client

    def run_with_client(self, client, max_tool_rounds=day3.MAX_TOOL_ROUNDS):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("day3.Groq", return_value=client):
                return day3.run_agent(
                    "Compare remote AI Engineer roles to my skills.",
                    max_tool_rounds=max_tool_rounds,
                )

    def test_multiple_tool_calls_in_one_round_match_results_to_ids(self):
        response = make_response(
            [
                make_tool_call("call-search", "search_jobs", '{"role":"AI Engineer"}'),
                make_tool_call(
                    "call-location",
                    "filter_jobs_by_location",
                    '{"location":"Remote"}',
                ),
            ]
        )
        client = self.make_client(
            [
                response,
                make_response(content="Here are the matching roles."),
            ]
        )

        answer, requested = self.run_with_client(client)

        self.assertEqual(answer, "Here are the matching roles.")
        self.assertEqual(
            requested,
            ["search_jobs", "filter_jobs_by_location"],
        )
        tool_messages = [
            message
            for message in client.chat.completions.create.call_args_list[1]
            .kwargs["messages"]
            if message["role"] == "tool"
        ]
        self.assertEqual(
            [message["tool_call_id"] for message in tool_messages],
            ["call-search", "call-location"],
        )
        search_result = json.loads(tool_messages[0]["content"])
        location_result = json.loads(tool_messages[1]["content"])
        self.assertEqual(search_result[0]["job_id"], "JOB-001")
        self.assertEqual(location_result[0]["job_id"], "JOB-002")

    def test_sequential_tool_calls_across_rounds(self):
        client = self.make_client(
            [
                make_response(
                    [make_tool_call("call-profile", "get_candidate_profile", "{}")]
                ),
                make_response(
                    [
                        make_tool_call(
                            "call-match",
                            "calculate_skill_match",
                            '{"job_id":"JOB-001"}',
                        )
                    ]
                ),
                make_response(content="The candidate matches two of three skills."),
            ]
        )

        answer, requested = self.run_with_client(client)

        self.assertEqual(
            answer,
            "The candidate matches two of three skills.",
        )
        self.assertEqual(
            requested,
            ["get_candidate_profile", "calculate_skill_match"],
        )
        final_messages = (
            client.chat.completions.create.call_args_list[2].kwargs["messages"]
        )
        self.assertEqual(
            [message["tool_call_id"] for message in final_messages if message["role"] == "tool"],
            ["call-profile", "call-match"],
        )

    def test_tool_round_limit(self):
        call_response = make_response(
            [make_tool_call("call-profile", "get_candidate_profile", "{}")]
        )
        client = self.make_client(
            [
                call_response,
                call_response,
                call_response,
            ]
        )

        answer, requested = self.run_with_client(client, max_tool_rounds=2)

        self.assertIn("Maximum of 2", answer)
        self.assertEqual(requested, ["get_candidate_profile"] * 2)
        self.assertEqual(client.chat.completions.create.call_count, 3)

    def test_api_error_is_returned_gracefully(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1")
        client = self.make_client([APIError("test API failure", request, body=None)])

        answer, requested = self.run_with_client(client)

        self.assertIn("Groq API error", answer)
        self.assertIn("test API failure", answer)
        self.assertEqual(requested, [])

    def test_malformed_response_is_returned_gracefully(self):
        client = self.make_client([SimpleNamespace(choices=[])])

        answer, requested = self.run_with_client(client)

        self.assertIn("malformed response", answer)
        self.assertEqual(requested, [])

    def test_demo_mode_runs_all_queries_without_live_api(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["day3.py", "--demo"]):
            with patch(
                "day3.run_agent",
                return_value=("Mocked response", ["search_jobs"]),
            ) as run_agent:
                with redirect_stdout(output):
                    day3.main()

        self.assertEqual(run_agent.call_count, len(day3.DEMO_QUERIES))
        self.assertIn("Tools requested: search_jobs", output.getvalue())
        self.assertIn("Mocked response", output.getvalue())


if __name__ == "__main__":
    unittest.main()
