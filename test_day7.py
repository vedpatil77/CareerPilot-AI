import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import day4
import day7


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def model_response(content=None, tool_calls=None):
    payload = {"role": "assistant", "content": content}
    if tool_calls:
        payload["tool_calls"] = tool_calls
    message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
        model_dump=Mock(return_value=payload),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_client(responses):
    client = SimpleNamespace()
    client.chat = SimpleNamespace()
    client.chat.completions = SimpleNamespace()
    client.chat.completions.create = Mock(side_effect=responses)
    return client


class GoalStateTests(unittest.TestCase):
    def test_goal_initialization(self):
        state = day7.GoalState("Find Python AI jobs", "session-1")

        self.assertEqual(state.original_goal, "Find Python AI jobs")
        self.assertEqual(state.status, "running")
        self.assertEqual(state.execution_history, [])
        self.assertEqual(state.completed_actions, [])
        self.assertEqual(state.remaining_objectives, [])

    def test_invalid_goal_and_step_limit_are_rejected(self):
        with self.assertRaises(ValueError):
            day7.GoalState("  ", "session-1")
        with self.assertRaises(ValueError):
            day7.GoalState("Find jobs", "session-1", max_steps=0)


class ToolSelectionAndExecutionTests(unittest.TestCase):
    def test_available_schemas_reuse_day2_day3_and_optional_rag(self):
        schemas = day7.build_tool_schemas(include_rag=True)
        names = {tool["function"]["name"] for tool in schemas}

        self.assertTrue(
            {
                "search_jobs",
                "count_jobs",
                "get_all_jobs",
                "calculate_skill_match",
                "retrieve_career_documents",
                "update_plan",
                "finish_goal",
            }.issubset(names)
        )
        self.assertEqual(
            len(names),
            len(schemas),
            "Tool schema names should not be duplicated.",
        )
        self.assertTrue(names.issubset(day7._tool_allowlist(SimpleNamespace()).keys()))

    def test_day2_only_tools_dispatch_through_day2(self):
        for tool_name, expected_result in (
            ("count_jobs", 5),
            ("get_all_jobs", [{"job_id": "JOB-001"}]),
        ):
            state = day7.GoalState("Use the Day 2 job tools", "session-1")
            with self.subTest(tool_name=tool_name):
                with patch(
                    "day7.day2.execute_tool",
                    return_value=expected_result,
                ) as day2_dispatch:
                    with patch("day7.day3.execute_tool") as day3_dispatch:
                        result = day7.execute_action(state, tool_name, {})

                self.assertEqual(result, expected_result)
                day2_dispatch.assert_called_once_with(tool_name, {})
                day3_dispatch.assert_not_called()

    def test_day3_tool_dispatch_uses_day3_dispatcher(self):
        state = day7.GoalState("Find remote jobs", "session-1")
        with patch(
            "day7.day3.execute_tool",
            return_value=[{"job_id": "JOB-002"}],
        ) as day3_dispatch:
            with patch("day7.day2.execute_tool") as day2_dispatch:
                result = day7.execute_action(
                    state,
                    "filter_jobs_by_location",
                    {"location": "Remote"},
                )

        self.assertEqual(result, [{"job_id": "JOB-002"}])
        day3_dispatch.assert_called_once_with(
            "filter_jobs_by_location",
            {"location": "Remote"},
        )
        day2_dispatch.assert_not_called()

    def test_successful_tool_execution_records_observation(self):
        state = day7.GoalState("Find AI Engineer jobs", "session-1")

        result = day7.execute_action(
            state,
            "search_jobs",
            {"skill": "Python", "role": "AI Engineer"},
        )

        self.assertIsInstance(result, list)
        self.assertTrue(result)
        self.assertEqual(state.step_count, 1)
        self.assertEqual(state.execution_history[0]["status"], "completed")
        self.assertEqual(state.completed_actions[0]["tool_name"], "search_jobs")

    def test_invalid_tool_is_rejected_without_execution(self):
        state = day7.GoalState("Do a task", "session-1")

        with patch("day7.day2.execute_tool") as day2_dispatch:
            with patch("day7.day3.execute_tool") as day3_dispatch:
                result = day7.execute_action(
                    state,
                    "run_shell",
                    {"command": "whoami"},
                )

        self.assertIn("Unknown tool", result["error"])
        self.assertEqual(state.step_count, 0)
        self.assertEqual(state.execution_history[0]["status"], "failed")
        day2_dispatch.assert_not_called()
        day3_dispatch.assert_not_called()

    def test_execute_action_rejects_invalid_retry_values(self):
        for invalid_retries in (-1, True, day7.MAX_RETRIES + 1, "1"):
            state = day7.GoalState("Find jobs", "session-1")
            with self.subTest(max_retries=invalid_retries):
                with patch("day7.day3.execute_tool") as dispatcher:
                    result = day7.execute_action(
                        state,
                        "search_jobs",
                        {"skill": "Python", "role": ""},
                        max_retries=invalid_retries,
                    )

                self.assertIn("max_retries", result["error"])
                self.assertEqual(state.step_count, 0)
                dispatcher.assert_not_called()

    def test_missing_required_tool_arguments_are_rejected(self):
        state = day7.GoalState("Compare with a job", "session-1")
        with patch("day7.day3.execute_tool") as dispatcher:
            result = day7.execute_action(state, "calculate_skill_match", {})

        self.assertIn("job_id", result["error"])
        self.assertEqual(state.step_count, 0)
        dispatcher.assert_not_called()

    def test_terminal_state_prevents_direct_tool_execution(self):
        state = day7.GoalState("Finish now", "session-1")
        day7.execute_action(
            state,
            "finish_goal",
            {
                "goal_complete": True,
                "summary": "Finished.",
                "remaining_objectives": [],
            },
        )

        with patch("day7.day3.execute_tool") as dispatcher:
            result = day7.execute_action(
                state,
                "search_jobs",
                {"skill": "", "role": ""},
            )

        self.assertEqual(state.status, "completed")
        self.assertIn("terminal state", result["error"])
        dispatcher.assert_not_called()

    def test_validate_tool_calls_rejects_malformed_and_empty_names(self):
        allowlist = day7._tool_allowlist()
        for invalid_name in ([], {}, None, 1, ""):
            with self.subTest(tool_name=invalid_name):
                calls, error = day7._validate_tool_calls(
                    [
                        {
                            "id": "call-invalid",
                            "function": {
                                "name": invalid_name,
                                "arguments": "{}",
                            },
                        }
                    ],
                    allowlist,
                )
                self.assertIsNone(calls)
                self.assertIn("non-empty name", error)

    def test_validate_tool_calls_returns_controlled_unknown_tool_result(self):
        calls, error = day7._validate_tool_calls(
            [
                {
                    "id": "call-unknown",
                    "function": {"name": "unknown_tool", "arguments": "{}"},
                }
            ],
            day7._tool_allowlist(),
        )

        self.assertIsNone(error)
        self.assertEqual(calls[0][3]["error"], "Unknown tool name.")

    def test_validate_tool_calls_enforces_per_response_cap(self):
        calls, error = day7._validate_tool_calls(
            [
                {
                    "id": "call-{}".format(index),
                    "function": {"name": "count_jobs", "arguments": "{}"},
                }
                for index in range(day7.MAX_TOOL_CALLS_PER_RESPONSE + 1)
            ],
            day7._tool_allowlist(),
        )

        self.assertIsNone(calls)
        self.assertIn("Too many tool calls", error)

    def test_invalid_arguments_are_rejected(self):
        state = day7.GoalState("Find jobs", "session-1")

        result = day7.execute_action(
            state,
            "search_jobs",
            {"skill": 42, "extra": "not allowed"},
        )

        self.assertIn("Unexpected", result["error"])
        self.assertEqual(state.step_count, 0)

    def test_failed_tool_execution_is_observed(self):
        state = day7.GoalState("Find jobs", "session-1")
        with patch(
            "day7.day3.execute_tool",
            return_value={"error": "Temporary local failure", "retryable": True},
        ):
            result = day7.execute_action(
                state,
                "search_jobs",
                {"skill": "", "role": ""},
            )

        self.assertIn("Temporary local failure", result["error"])
        self.assertEqual(state.execution_history[0]["status"], "failed")
        self.assertEqual(state.retry_counts[next(iter(state.retry_counts))], 1)

    def test_retries_are_bounded(self):
        state = day7.GoalState("Retry search", "session-1", max_steps=8)
        with patch(
            "day7.day3.execute_tool",
            return_value={"error": "Temporary failure", "retryable": True},
        ) as execute:
            for _ in range(day7.MAX_RETRIES + 2):
                result = day7.execute_action(
                    state,
                    "search_jobs",
                    {"skill": "Python", "role": ""},
                )

        self.assertEqual(execute.call_count, day7.MAX_RETRIES + 1)
        self.assertIn("Retry limit reached", result["error"])
        self.assertEqual(state.step_count, day7.MAX_RETRIES + 1)

    def test_maximum_execution_steps_stop_more_tools(self):
        state = day7.GoalState("Find jobs", "session-1", max_steps=1)

        day7.execute_action(
            state,
            "search_jobs",
            {"skill": "Python", "role": ""},
        )
        result = day7.execute_action(
            state,
            "count_jobs",
            {},
        )

        self.assertEqual(state.step_count, 1)
        self.assertIn("Maximum execution steps", result["error"])
        self.assertEqual(state.status, "stopped")

    def test_plan_update_and_goal_completion(self):
        state = day7.GoalState("Find and compare jobs", "session-1")
        plan = day7.execute_action(
            state,
            "update_plan",
            {"objectives": ["Find roles", "Compare skills"], "reason": "Goal needs both."},
        )
        completed = day7.execute_action(
            state,
            "finish_goal",
            {
                "goal_complete": True,
                "summary": "Completed from tool results.",
                "remaining_objectives": [],
            },
        )

        self.assertTrue(plan["updated"])
        self.assertEqual(state.current_plan, ["Find roles", "Compare skills"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(state.status, "completed")


class AutonomousLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = day4.ConversationStore(
            Path(self.temp_dir.name) / "memory.json"
        )
        self.session_id = self.store.create_session()

    def tearDown(self):
        self.temp_dir.cleanup()

    def run_agent(self, client, **kwargs):
        return day7.run_autonomous_agent(
            "Find Python AI Engineer jobs.",
            self.store,
            self.session_id,
            client=client,
            **kwargs
        )

    def test_autonomous_loop_selects_tools_observes_and_completes_goal(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-plan",
                            "update_plan",
                            {
                                "objectives": ["Find roles", "Summarize results"],
                                "reason": "Search first.",
                            },
                        )
                    ]
                ),
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-search",
                            "search_jobs",
                            {"skill": "Python", "role": "AI Engineer"},
                        )
                    ]
                ),
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-finish",
                            "finish_goal",
                            {
                                "goal_complete": True,
                                "summary": "Found a matching fictional listing.",
                                "remaining_objectives": [],
                            },
                        )
                    ]
                ),
            ]
        )

        answer, state = self.run_agent(client)

        self.assertEqual(state.status, "completed")
        self.assertEqual(state.step_count, 1)
        self.assertIn("matching fictional listing", answer)
        self.assertEqual(client.chat.completions.create.call_count, 3)
        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        self.assertIn("call-plan", json.dumps(sent))
        self.assertIn("Search first", json.dumps(sent))

    def test_multiple_tool_calls_in_one_response_are_executed_and_recorded(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call("call-search", "search_jobs", {"skill": "Python"}),
                        tool_call("call-count", "count_jobs", {}),
                    ]
                ),
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-finish",
                            "finish_goal",
                            {
                                "goal_complete": True,
                                "summary": "Searched Python jobs and counted listings.",
                                "remaining_objectives": [],
                            },
                        )
                    ]
                ),
            ]
        )

        answer, state = self.run_agent(client)

        self.assertEqual(state.status, "completed")
        self.assertEqual(state.step_count, 2)
        self.assertEqual(
            [item["tool_name"] for item in state.execution_history],
            ["search_jobs", "count_jobs"],
        )
        self.assertIn("counted listings", answer)
        next_request = client.chat.completions.create.call_args_list[1].kwargs[
            "messages"
        ]
        tool_messages = [
            item for item in next_request if item.get("role") == "tool"
        ]
        self.assertEqual(
            [item["tool_call_id"] for item in tool_messages],
            ["call-search", "call-count"],
        )

    def test_step_limit_still_allows_finish_decision_after_last_step(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-search",
                            "search_jobs",
                            {"skill": "Python", "role": ""},
                        )
                    ]
                ),
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-finish",
                            "finish_goal",
                            {
                                "goal_complete": True,
                                "summary": "The search is complete.",
                                "remaining_objectives": [],
                            },
                        )
                    ]
                ),
            ]
        )

        answer, state = self.run_agent(client, max_steps=1)

        self.assertEqual(state.status, "completed")
        self.assertEqual(state.step_count, 1)
        self.assertIn("search is complete", answer)

    def test_retry_limit_prevents_infinite_repeated_failures(self):
        with patch(
            "day7.day3.execute_tool",
            return_value={"error": "Temporary failure", "retryable": True},
        ):
            client = make_client(
                [
                    model_response(
                        tool_calls=[
                            tool_call(
                                "call-1",
                                "search_jobs",
                                {"skill": "", "role": ""},
                            )
                        ]
                    ),
                    model_response(
                        tool_calls=[
                            tool_call(
                                "call-2",
                                "search_jobs",
                                {"skill": "", "role": ""},
                            )
                        ]
                    ),
                    model_response(
                        tool_calls=[
                            tool_call(
                                "call-3",
                                "search_jobs",
                                {"skill": "", "role": ""},
                            )
                        ]
                    ),
                    model_response(
                        tool_calls=[
                            tool_call(
                                "call-finish",
                                "finish_goal",
                                {
                                    "goal_complete": False,
                                    "summary": "Could not complete the search.",
                                    "remaining_objectives": ["Retry search"],
                                },
                            )
                        ]
                    ),
                ]
            )
            answer, state = self.run_agent(client, max_retries=1)

        self.assertEqual(state.status, "stopped")
        self.assertEqual(state.step_count, 2)
        self.assertEqual(client.chat.completions.create.call_count, 4)
        self.assertTrue(
            any(
                "Retry limit reached" in json.dumps(item["result"])
                for item in state.execution_history
            )
        )

    def test_decision_round_limit_prevents_no_progress_loop(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "plan-{}".format(index),
                            "update_plan",
                            {"objectives": ["Still working"], "reason": "Update."},
                        )
                    ]
                )
                for index in range(3)
            ]
        )

        answer, state = self.run_agent(client, max_rounds=3)

        self.assertEqual(state.status, "stopped")
        self.assertIn("decision rounds", state.stop_reason)
        self.assertEqual(client.chat.completions.create.call_count, 3)
        self.assertIn("Maximum autonomous decision rounds", answer)

    def test_invalid_tool_is_rejected_and_recorded_without_execution(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-shell",
                            "run_shell",
                            {"command": "not permitted"},
                        )
                    ]
                )
            ]
        )

        answer, state = self.run_agent(client, max_rounds=1)

        self.assertEqual(state.status, "stopped")
        self.assertEqual(state.execution_history[0]["status"], "failed")
        self.assertIn("Unknown tool", json.dumps(state.execution_history[0]))
        self.assertIn("not permitted", json.dumps(state.execution_history[0]))

    def test_malformed_tool_arguments_stop_safely(self):
        invalid_call = tool_call("call-bad", "search_jobs", {})
        invalid_call["function"]["arguments"] = "not json"
        client = make_client([model_response(tool_calls=[invalid_call])])

        answer, state = self.run_agent(client, max_rounds=1)

        self.assertEqual(state.status, "stopped")
        self.assertEqual(state.execution_history[0]["status"], "failed")
        self.assertIn("not valid JSON", json.dumps(state.execution_history[0]))

    def test_rag_tool_uses_mocked_local_retriever(self):
        rag_store = SimpleNamespace(
            search=Mock(
                return_value=[
                    {
                        "source": "career.md",
                        "chunk_index": 0,
                        "score": 0.8,
                        "text": "Python is a useful career skill.",
                    }
                ]
            )
        )
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-rag",
                            "retrieve_career_documents",
                            {"question": "Which skills are useful?"},
                        )
                    ]
                ),
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-finish",
                            "finish_goal",
                            {
                                "goal_complete": True,
                                "summary": "career.md says Python is useful.",
                                "remaining_objectives": [],
                            },
                        )
                    ]
                ),
            ]
        )

        answer, state = self.run_agent(client, rag_store=rag_store)

        rag_store.search.assert_called_once_with("Which skills are useful?")
        self.assertEqual(state.status, "completed")
        self.assertIn("career.md", answer)

    def test_api_error_stops_and_persists_goal_state(self):
        from groq import APIError
        import httpx

        request = httpx.Request("POST", "https://api.groq.com/openai/v1")
        client = make_client([APIError("offline", request, body=None)])

        answer, state = self.run_agent(client)

        self.assertEqual(state.status, "stopped")
        self.assertIn("Groq API error", state.stop_reason)
        messages = self.store.get_messages(self.session_id)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("day7_goal_state", messages[-1]["content"])
        self.assertIn("Groq API error", answer)

    def test_malformed_response_stops_without_infinite_loop(self):
        client = make_client([SimpleNamespace(choices=[])])

        answer, state = self.run_agent(client)

        self.assertEqual(state.status, "stopped")
        self.assertIn("malformed response", state.stop_reason)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertIn("malformed response", answer)

    def test_memory_preserves_tool_call_relationships_and_goal_state(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-profile",
                            "get_candidate_profile",
                            {},
                        )
                    ]
                ),
                model_response(
                    tool_calls=[
                        tool_call(
                            "call-finish",
                            "finish_goal",
                            {
                                "goal_complete": True,
                                "summary": "Profile retrieved.",
                                "remaining_objectives": [],
                            },
                        )
                    ]
                ),
            ]
        )

        self.run_agent(client)
        messages = self.store.get_messages(self.session_id)
        assistant_calls = [
            item
            for item in messages
            if item["role"] == "assistant" and item.get("tool_calls")
        ]
        tool_results = [item for item in messages if item["role"] == "tool"]
        self.assertEqual(len(assistant_calls), 2)
        self.assertEqual(len(tool_results), 2)
        self.assertEqual(
            assistant_calls[0]["tool_calls"][0]["id"],
            tool_results[0]["tool_call_id"],
        )
        self.assertEqual(
            assistant_calls[1]["tool_calls"][0]["id"],
            tool_results[1]["tool_call_id"],
        )
        self.assertIn("day7_goal_state", messages[-1]["content"])
        self.assertIn("execution_history", messages[-1]["content"])

    def test_invalid_goal_and_session_are_rejected(self):
        answer, state = day7.run_autonomous_agent(
            " ",
            self.store,
            self.session_id,
            client=make_client([]),
        )
        self.assertIn("non-empty", answer)
        self.assertIsNone(state)

        answer, state = day7.run_autonomous_agent(
            "Find jobs",
            self.store,
            "invalid-session",
            client=make_client([]),
        )
        self.assertIn("Invalid session", answer)
        self.assertIsNone(state)


if __name__ == "__main__":
    unittest.main()
