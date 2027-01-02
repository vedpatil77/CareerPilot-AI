import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from groq import APIError

import day5
import day4


def make_response(content=None, model_dump=None):
    payload = model_dump or {"role": "assistant", "content": content}
    message = SimpleNamespace(
        content=content,
        model_dump=Mock(return_value=payload),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)]
    )


def make_client(responses):
    client = SimpleNamespace()
    client.chat = SimpleNamespace()
    client.chat.completions = SimpleNamespace()
    client.chat.completions.create = Mock(side_effect=responses)
    return client


class PlanValidationTests(unittest.TestCase):
    def test_validate_valid_plan_and_defaults_optional_arguments(self):
        plan = day5.validate_task_plan(
            {
                "tasks": [
                    {
                        "id": "task-1",
                        "description": "Find remote AI roles",
                        "tool_name": "search_jobs",
                        "arguments": {"role": "AI Engineer", "skill": ""},
                    },
                    {
                        "id": "task-2",
                        "description": "Filter for remote",
                        "tool_name": "filter_jobs_by_location",
                        "arguments": None,
                    },
                    {
                        "id": "task-3",
                        "description": "Compare discovered jobs",
                        "tool_name": "calculate_skill_match",
                        "arguments": {"job_id": "$job_ids"},
                    },
                    {
                        "id": "task-4",
                        "description": "Get candidate profile",
                        "tool_name": "get_candidate_profile",
                        "arguments": None,
                    },
                ]
            }
        )

        self.assertEqual(len(plan["tasks"]), 4)
        self.assertEqual(
            plan["tasks"][1]["arguments"],
            {"location": ""},
        )
        self.assertEqual(plan["tasks"][3]["arguments"], {})

    def test_reject_unknown_tool_unexpected_arguments_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            day5.validate_task_plan(
                {
                    "tasks": [
                        {
                            "id": "same",
                            "description": "Unknown",
                            "tool_name": "delete_jobs",
                            "arguments": {},
                        }
                    ]
                }
            )

        with self.assertRaises(ValueError):
            day5.validate_task_plan(
                {
                    "tasks": [
                        {
                            "id": "task-1",
                            "description": "Search",
                            "tool_name": "search_jobs",
                            "arguments": {"unexpected": "value"},
                        }
                    ]
                }
            )

        with self.assertRaises(ValueError):
            day5.validate_task_plan(
                {
                    "tasks": [
                        {
                            "id": "same",
                            "description": "First",
                            "tool_name": "get_candidate_profile",
                            "arguments": {},
                        },
                        {
                            "id": "same",
                            "description": "Second",
                            "tool_name": "get_candidate_profile",
                            "arguments": {},
                        },
                    ]
                }
            )

    def test_reject_missing_calculate_job_id_and_empty_plan(self):
        with self.assertRaises(ValueError):
            day5.validate_task_plan(
                {"tasks": [
                    {
                        "id": "task-1",
                        "description": "Compare",
                        "tool_name": "calculate_skill_match",
                        "arguments": {},
                    }
                ]}
            )
        with self.assertRaises(ValueError):
            day5.validate_task_plan({"tasks": []})


class PlanningTests(unittest.TestCase):
    def test_create_plan_accepts_json_code_fence(self):
        plan_json = json.dumps(
            {
                "tasks": [
                    {
                        "id": "task-1",
                        "description": "Find remote AI roles",
                        "tool_name": "filter_jobs_by_location",
                        "arguments": {"location": "Remote"},
                    }
                ]
            }
        )
        client = make_client(
            [make_response(content="```json\n{}\n```".format(plan_json))]
        )

        plan, error = day5.create_plan(
            client,
            "Find remote AI Engineer jobs.",
        )

        self.assertIsNone(error)
        self.assertEqual(plan["tasks"][0]["tool_name"], "filter_jobs_by_location")

    def test_create_plan_rejects_malformed_json(self):
        client = make_client([make_response(content="{not valid json")])

        plan, error = day5.create_plan(client, "Find jobs")

        self.assertIsNone(plan)
        self.assertIn("Malformed or invalid workflow plan", error)

    def test_create_plan_handles_api_error(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1")
        client = make_client(
            [APIError("planning failed", request, body=None)]
        )

        plan, error = day5.create_plan(client, "Find jobs")

        self.assertIsNone(plan)
        self.assertIn("Groq API error while planning", error)


class WorkflowExecutionTests(unittest.TestCase):
    def test_execute_task_uses_actual_day3_job_search(self):
        state = day5.WorkflowState("session-1", "Find Python jobs")
        state.add_task(
            "task-1",
            "Find Python jobs",
            "search_jobs",
            {"skill": "Python", "role": ""},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "completed")
        self.assertTrue(state.job_ids)
        self.assertEqual(state.step_count, 1)
        self.assertNotIn("error", state.tasks[0]["result"] or {})

    def test_placeholder_matches_actual_discovered_job_ids(self):
        state = day5.WorkflowState("session-1", "Compare remote AI jobs")
        state.add_task(
            "task-1",
            "Search AI roles",
            "search_jobs",
            {"skill": "", "role": "AI Engineer"},
        )
        state.add_task(
            "task-2",
            "Filter remote",
            "filter_jobs_by_location",
            {"location": "Remote"},
        )
        state.add_task(
            "task-3",
            "Compare matches",
            "calculate_skill_match",
            {"job_id": "$job_ids"},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "completed")
        self.assertEqual(state.tasks[1]["status"], "completed")
        self.assertEqual(state.tasks[2]["status"], "completed")
        self.assertEqual(state.job_ids, ["JOB-005"])
        match_results = state.tasks[2]["result"]
        self.assertEqual(match_results[0]["job_id"], "JOB-005")

    def test_placeholder_fails_when_no_job_ids_are_available(self):
        state = day5.WorkflowState("session-1", "Compare jobs")
        state.add_task(
            "task-1",
            "Compare matches",
            "calculate_skill_match",
            {"job_id": "$job_ids"},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "failed")
        self.assertIn("No actual job IDs", state.tasks[0]["error"])

    def test_unknown_job_id_task_returns_failed_status(self):
        state = day5.WorkflowState("session-1", "Compare unknown job")
        state.add_task(
            "task-1",
            "Compare unknown job",
            "calculate_skill_match",
            {"job_id": "JOB-999"},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "failed")
        self.assertIn("Unknown job ID", state.tasks[0]["error"])

    def test_maximum_step_limit_marks_remaining_tasks_failed(self):
        state = day5.WorkflowState(
            "session-1",
            "Run multiple tasks",
            max_steps=1,
        )
        for index in range(3):
            state.add_task(
                "task-{}".format(index + 1),
                "Search {}".format(index + 1),
                "search_jobs",
                {"skill": "", "role": ""},
            )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "completed")
        self.assertEqual(state.tasks[1]["status"], "failed")
        self.assertEqual(state.tasks[2]["status"], "failed")
        self.assertEqual(state.step_count, 1)

    def test_placeholder_exact_step_limit_completes_last_job(self):
        state = day5.WorkflowState(
            "session-1",
            "Compare the only discovered job",
            max_steps=1,
        )
        state.job_ids = ["JOB-005"]
        state.add_task(
            "task-1",
            "Compare discovered job",
            "calculate_skill_match",
            {"job_id": "$job_ids"},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "completed")
        self.assertEqual(state.step_count, 1)
        self.assertEqual(state.tasks[0]["result"][0]["job_id"], "JOB-005")
        self.assertIsNone(state.tasks[0]["error"])

    def test_placeholder_exceeding_step_limit_fails_uncompleted_jobs(self):
        state = day5.WorkflowState(
            "session-1",
            "Compare all discovered jobs",
            max_steps=1,
        )
        state.job_ids = ["JOB-001", "JOB-002"]
        state.add_task(
            "task-1",
            "Compare discovered jobs",
            "calculate_skill_match",
            {"job_id": "$job_ids"},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "failed")
        self.assertEqual(state.step_count, 1)
        self.assertEqual(len(state.tasks[0]["result"]), 1)
        self.assertIn(
            "Maximum workflow steps reached",
            state.tasks[0]["error"],
        )

    def test_empty_job_search_result_is_completed_without_fabricated_jobs(self):
        state = day5.WorkflowState("session-1", "Search nonexistent jobs")
        state.add_task(
            "task-1",
            "Search nonexistent jobs",
            "search_jobs",
            {"skill": "NoSuchSkill", "role": "NoSuchRole"},
        )

        day5.execute_workflow(state)

        self.assertEqual(state.tasks[0]["status"], "completed")
        self.assertEqual(state.tasks[0]["result"], [])
        self.assertEqual(state.job_ids, [])
        self.assertEqual(state.step_count, 1)

    def test_failed_tool_execution_is_recorded_in_task_status_and_reflection(self):
        state = day5.WorkflowState("session-1", "Use a failing tool")
        state.add_task(
            "task-1",
            "Search jobs",
            "search_jobs",
            {"skill": "", "role": ""},
        )

        with patch(
            "day5.day3.execute_tool",
            return_value={"error": "Simulated tool failure"},
        ):
            day5.execute_workflow(state)

        reflection = day5.reflect_on_results(state)

        self.assertEqual(state.tasks[0]["status"], "failed")
        self.assertEqual(state.tasks[0]["error"], "Simulated tool failure")
        self.assertEqual(state.tasks[0]["result"]["error"], "Simulated tool failure")
        self.assertEqual(reflection["failed_count"], 1)
        self.assertFalse(reflection["all_tasks_completed"])


class ReflectionAndPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.memory_path = Path(self.temporary_directory.name) / "memory.json"
        self.store = day4.ConversationStore(self.memory_path)
        self.session_id = self.store.create_session()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_reflect_collects_actual_missing_skills_and_incomplete_tasks(self):
        state = day5.WorkflowState("session-1", "Analyze a job")
        state.add_task(
            "task-1",
            "Compare JOB-001",
            "calculate_skill_match",
            {"job_id": "JOB-001"},
        )
        day5.execute_workflow(state)
        reflection = day5.reflect_on_results(state)

        self.assertEqual(reflection["completed_count"], 1)
        self.assertEqual(reflection["failed_count"], 0)
        self.assertIn("LLMs", reflection["missing_skills"])
        self.assertIn("JOB-001", reflection["matched_job_ids"])
        self.assertTrue(reflection["all_tasks_completed"])

    def test_reflect_reports_failed_and_pending_tasks(self):
        state = day5.WorkflowState("session-1", "Incomplete")
        state.add_task(
            "task-1",
            "Compare unknown",
            "calculate_skill_match",
            {"job_id": "JOB-999"},
        )
        day5.execute_workflow(state)

        reflection = day5.reflect_on_results(state)

        self.assertEqual(reflection["failed_count"], 1)
        self.assertEqual(len(reflection["incomplete_tasks"]), 1)
        self.assertFalse(reflection["all_tasks_completed"])

    def test_generate_final_response_uses_mocked_groq(self):
        state = day5.WorkflowState("session-1", "Analyze")
        state.add_task(
            "task-1",
            "Compare JOB-001",
            "calculate_skill_match",
            {"job_id": "JOB-001"},
        )
        day5.execute_workflow(state)
        reflection = day5.reflect_on_results(state)
        client = make_client(
            [make_response(content="Grounded career report.")]
        )

        answer = day5.generate_final_response(client, state, reflection)

        self.assertEqual(answer, "Grounded career report.")

    def test_generate_final_response_falls_back_when_api_fails(self):
        state = day5.WorkflowState("session-1", "Analyze")
        state.add_task(
            "task-1",
            "Compare unknown",
            "calculate_skill_match",
            {"job_id": "JOB-999"},
        )
        day5.execute_workflow(state)
        reflection = day5.reflect_on_results(state)
        request = httpx.Request("POST", "https://api.groq.com/openai/v1")
        client = make_client(
            [APIError("final failed", request, body=None)]
        )

        answer = day5.generate_final_response(client, state, reflection)

        self.assertIn("CareerPilot Day 5 workflow report", answer)
        self.assertIn("JOB-999", answer)

    def test_run_workflow_persists_completed_conversation(self):
        plan = json.dumps(
            {
                "tasks": [
                    {
                        "id": "task-1",
                        "description": "Get candidate profile",
                        "tool_name": "get_candidate_profile",
                        "arguments": {},
                    }
                ]
            }
        )
        client = make_client(
            [
                make_response(content=plan),
                make_response(content="Your fictional profile is ready."),
            ]
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            answer, tools, state = day5.run_workflow(
                self.store,
                self.session_id,
                "Show my candidate profile",
                client=client,
            )

        self.assertEqual(answer, "Your fictional profile is ready.")
        self.assertEqual(tools, ["get_candidate_profile"])
        self.assertIsNotNone(state)
        messages = self.store.get_messages(self.session_id)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")

    def test_run_workflow_handles_invalid_input_and_malformed_plans(self):
        answer, tools, state = day5.run_workflow(
            self.store,
            self.session_id,
            "   ",
            client=make_client([]),
        )
        self.assertIn("non-empty", answer)
        self.assertEqual(tools, [])
        self.assertIsNone(state)

        client = make_client([make_response(content="{invalid json")])
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            answer, tools, state = day5.run_workflow(
                self.store,
                self.session_id,
                "Create a career plan",
                client=client,
            )
        self.assertIn("Malformed or invalid workflow plan", answer)
        self.assertEqual(tools, [])
        self.assertIsNotNone(state)

    def test_run_workflow_rejects_invalid_session(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            answer, tools, state = day5.run_workflow(
                self.store,
                "not-a-uuid",
                "Find jobs",
                client=make_client([]),
            )

        self.assertIn("Invalid session", answer)
        self.assertEqual(tools, [])
        self.assertIsNone(state)


if __name__ == "__main__":
    unittest.main()
