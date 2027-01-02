import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import day3
import day8


class MockAPIError(day8.APIError):
    def __init__(self):
        Exception.__init__(self, "mock API failure")

    def __str__(self):
        return "mock API failure"


def model_response(content=None, tool_calls=None):
    payload = {"role": "assistant", "content": content}
    if tool_calls is not None:
        payload["tool_calls"] = tool_calls
    message = SimpleNamespace(
        model_dump=Mock(return_value=payload),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def delegation_response(delegations):
    return model_response(
        tool_calls=[
            tool_call(
                "delegate-1",
                "delegate_to_agents",
                {"delegations": delegations},
            )
        ]
    )


def make_client(responses):
    client = SimpleNamespace()
    client.chat = SimpleNamespace()
    client.chat.completions = SimpleNamespace()
    client.chat.completions.create = Mock(side_effect=responses)
    return client


class JobSearchAgentTests(unittest.TestCase):
    def test_job_search_uses_allowlisted_day3_tool_and_returns_structured_jobs(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "search-1",
                            "search_jobs",
                            {"skill": "Python", "role": "AI Engineer"},
                        )
                    ]
                ),
                model_response(content="Found a matching fictional listing."),
            ]
        )

        result = day8.JobSearchAgent(client).run(
            {
                "goal": "Find Python AI jobs.",
                "task": "Search for AI Engineer jobs requiring Python.",
            }
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.output["fictional_sample_data"])
        self.assertEqual(
            [job["job_id"] for job in result.output["jobs"]],
            ["JOB-001", "JOB-005"],
        )
        second_messages = client.chat.completions.create.call_args_list[1].kwargs[
            "messages"
        ]
        tool_message = next(
            message for message in second_messages if message["role"] == "tool"
        )
        self.assertEqual(tool_message["tool_call_id"], "search-1")

    def test_job_search_rejects_unknown_tool_without_dispatch(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[tool_call("unsafe-1", "run_shell", {})]
                )
            ]
        )

        result = day8.JobSearchAgent(client).run(
            {"goal": "Find jobs.", "task": "Search jobs."}
        )

        self.assertEqual(result.status, "failed")
        self.assertIn("invalid tool", result.error)
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_job_search_rejects_malformed_arguments_without_dispatch(self):
        response = model_response(
            tool_calls=[
                {
                    "id": "bad-args",
                    "type": "function",
                    "function": {
                        "name": "search_jobs",
                        "arguments": "{",
                    },
                }
            ]
        )
        client = make_client(
            [response, model_response(content="No valid search was executed.")]
        )

        with patch.object(day8.JobSearchAgent, "_execute_tool") as dispatcher:
            result = day8.JobSearchAgent(client).run(
                {"goal": "Find jobs.", "task": "Search for Python jobs."}
            )

        self.assertEqual(result.status, "completed")
        self.assertEqual(
            result.output["tool_errors"],
            [{"tool": "search_jobs", "error": "Tool arguments are not valid JSON."}],
        )
        dispatcher.assert_not_called()

    def test_job_search_can_search_then_filter_in_one_response(self):
        client = make_client(
            [
                model_response(
                    tool_calls=[
                        tool_call(
                            "search-python-ai",
                            "search_jobs",
                            {"skill": "Python", "role": "AI"},
                        ),
                        tool_call(
                            "filter-remote",
                            "filter_jobs_by_location",
                            {"location": "Remote"},
                        ),
                    ]
                ),
                model_response(content="Filtered remote results."),
            ]
        )

        result = day8.JobSearchAgent(client).run(
            {
                "goal": "Find remote Python AI jobs.",
                "task": "Search for Python AI jobs and filter to remote.",
            }
        )

        self.assertEqual(
            [job["job_id"] for job in result.output["jobs"]],
            ["JOB-005"],
        )
        tool_messages = [
            item
            for item in client.chat.completions.create.call_args_list[1].kwargs[
                "messages"
            ]
            if item.get("role") == "tool"
        ]
        self.assertEqual(
            [item["tool_call_id"] for item in tool_messages],
            ["search-python-ai", "filter-remote"],
        )

    def test_job_search_rejects_too_many_calls_before_dispatch(self):
        response = model_response(
            tool_calls=[
                tool_call("count-{}".format(index), "get_all_jobs", {})
                for index in range(day8.MAX_TOOL_CALLS_PER_RESPONSE + 1)
            ]
        )
        client = make_client([response])

        with patch.object(day8.JobSearchAgent, "_execute_tool") as dispatcher:
            result = day8.JobSearchAgent(client).run(
                {"goal": "Find jobs.", "task": "List sample jobs."}
            )

        self.assertEqual(result.status, "failed")
        self.assertIn("tool-call limit", result.error)
        dispatcher.assert_not_called()

    def test_job_search_tool_round_limit_stops_repeated_calls(self):
        response_calls = [
            model_response(
                tool_calls=[
                    tool_call(
                        "search-{}".format(index),
                        "search_jobs",
                        {"skill": "Python", "role": ""},
                    )
                ]
            )
            for index in range(day8.MAX_JOB_SEARCH_TOOL_ROUNDS + 1)
        ]
        client = make_client(response_calls)

        with patch.object(day8.JobSearchAgent, "_execute_tool", return_value=[]):
            result = day8.JobSearchAgent(client).run(
                {"goal": "Find Python jobs.", "task": "Search Python jobs."}
            )

        self.assertEqual(result.status, "failed")
        self.assertIn("Maximum job-search tool rounds", result.error)
        self.assertEqual(
            client.chat.completions.create.call_count,
            day8.MAX_JOB_SEARCH_TOOL_ROUNDS,
        )

    def test_job_search_reports_api_error_as_retryable(self):
        client = make_client([MockAPIError()])

        result = day8.JobSearchAgent(client).run(
            {"goal": "Find jobs.", "task": "Search jobs."}
        )

        self.assertEqual(result.status, "failed")
        self.assertTrue(result.retryable)
        self.assertIn("Groq API error", result.error)

    def test_job_search_rejects_invalid_round_limit(self):
        for value in (0, True, day8.MAX_JOB_SEARCH_TOOL_ROUNDS + 1):
            with self.subTest(max_rounds=value):
                with self.assertRaises(ValueError):
                    day8.JobSearchAgent(make_client([]), max_rounds=value)


class ResumeAndSkillGapAgentTests(unittest.TestCase):
    def setUp(self):
        self.jobs = day3.search_jobs(skill="Python", role="AI Engineer")

    def test_resume_analysis_reports_only_profile_facts(self):
        result = day8.ResumeAnalysisAgent().run({"jobs": self.jobs})

        self.assertEqual(result.status, "completed")
        self.assertIn("Python", result.output["candidate_skills"])
        self.assertTrue(result.output["projects"])
        self.assertIn("No employment history", result.output["employment_history"])
        self.assertEqual(
            result.output["job_comparisons"][0]["job_id"],
            "JOB-001",
        )

    def test_skill_gap_uses_real_match_results_and_creates_roadmap(self):
        result = day8.SkillGapAgent().run({"jobs": self.jobs})

        self.assertEqual(result.status, "completed")
        match = result.output["job_matches"][0]
        self.assertEqual(match["job_id"], "JOB-001")
        self.assertEqual(match["missing_skills"], ["LLMs"])
        self.assertEqual(result.output["missing_skills"], ["LLMs", "NLP"])
        self.assertIn("portfolio project", result.output["learning_roadmap"][0]["steps"][1])

    def test_skill_gap_handles_empty_jobs(self):
        result = day8.SkillGapAgent().run({"jobs": []})

        self.assertEqual(result.output["job_matches"], [])
        self.assertEqual(result.output["learning_roadmap"], [])


class ResearchAgentTests(unittest.TestCase):
    def test_research_returns_sources_from_local_rag(self):
        store = SimpleNamespace(
            search=Mock(
                return_value=[
                    {
                        "source": "career-guide.md",
                        "chunk_index": 1,
                        "score": 0.81,
                        "text": "Practice Python with projects.",
                    }
                ]
            )
        )

        result = day8.ResearchAgent(store).run(
            {"question": "How do I practice Python?"}
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.output["found"])
        self.assertEqual(result.output["sources"], ["career-guide.md"])
        store.search.assert_called_once_with("How do I practice Python?")

    def test_research_gracefully_handles_missing_rag_index(self):
        result = day8.ResearchAgent(
            None,
            "No local index is available.",
        ).run({"question": "What should I learn?"})

        self.assertEqual(result.status, "completed")
        self.assertFalse(result.output["available"])
        self.assertFalse(result.output["found"])
        self.assertEqual(result.output["sources"], [])


class CoordinatorTests(unittest.TestCase):
    def test_delegation_validation_rejects_unknown_and_duplicate_agents(self):
        with self.assertRaisesRegex(ValueError, "unknown specialist"):
            day8._validate_delegations(
                delegation_response(
                    [{"agent": "shell", "task": "Run a command"}]
                )
            )
        with self.assertRaisesRegex(ValueError, "more than once"):
            day8._validate_delegations(
                delegation_response(
                    [
                        {"agent": "research", "task": "Find guidance."},
                        {"agent": "research", "task": "Find more guidance."},
                    ]
                )
            )

    def test_delegation_validation_enforces_agent_execution_limit(self):
        too_many = [
            {"agent": name, "task": "Complete the assigned career task."}
            for name in day8.AGENT_NAMES
        ] + [{"agent": "research", "task": "Duplicate is not allowed."}]

        with self.assertRaisesRegex(ValueError, "between one and"):
            day8._validate_delegations(delegation_response(too_many))

    def test_coordinator_selects_and_sorts_requested_specialists(self):
        client = make_client(
            [
                delegation_response(
                    [
                        {"agent": "skill_gap", "task": "Find skill gaps."},
                        {"agent": "job_search", "task": "Find matching jobs."},
                    ]
                )
            ]
        )
        state = day8.SharedState("Find Python AI jobs.")

        plan = day8.CoordinatorAgent(client).select_agents(
            state.original_goal,
            state,
        )

        self.assertEqual(
            [item["agent"] for item in plan],
            ["job_search", "skill_gap"],
        )
        self.assertEqual(state.coordinator_rounds, 1)
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["model"],
            day8.MODEL,
        )

    def test_coordinator_api_failure_is_reported_in_shared_state(self):
        client = make_client([MockAPIError()])

        report, state = day8.run_multi_agent(
            "Find a Python career path.",
            client=client,
        )

        self.assertEqual(state.status, "failed")
        self.assertIn("Coordinator API error", report)
        self.assertEqual(state.selected_agents, [])

    def test_multiple_specialists_collaborate_and_share_only_needed_context(self):
        plan = [
            {"agent": "job_search", "task": "Find Python AI Engineer jobs."},
            {"agent": "resume_analysis", "task": "Compare the sample profile."},
            {"agent": "skill_gap", "task": "Identify missing job skills."},
            {"agent": "research", "task": "Find local career guidance."},
        ]
        client = make_client(
            [
                delegation_response(plan),
                model_response(
                    tool_calls=[
                        tool_call(
                            "job-search-1",
                            "search_jobs",
                            {"skill": "Python", "role": "AI Engineer"},
                        )
                    ]
                ),
                model_response(content="Found one fictional job listing."),
                model_response(content="Grounded combined career report."),
            ]
        )
        rag_store = SimpleNamespace(
            search=Mock(
                return_value=[
                    {
                        "source": "career.md",
                        "chunk_index": 0,
                        "score": 0.7,
                        "text": "Use projects to practice.",
                    }
                ]
            )
        )
        events = []

        report, state = day8.run_multi_agent(
            "Find Python AI Engineer jobs and compare my skills.",
            client=client,
            rag_store=rag_store,
            progress_callback=lambda agent, status: events.append(
                (agent, status)
            ),
        )

        self.assertEqual(report, "Grounded combined career report.")
        self.assertEqual(state.status, "completed")
        self.assertEqual(state.coordinator_rounds, 2)
        self.assertEqual(state.specialist_execution_count, 4)
        self.assertEqual(
            state.selected_agents,
            ["job_search", "resume_analysis", "skill_gap", "research"],
        )
        self.assertEqual(state.agents["job_search"].output["jobs"][0]["job_id"], "JOB-001")
        self.assertEqual(
            state.agents["resume_analysis"].input["jobs"][0]["job_id"],
            "JOB-001",
        )
        self.assertNotIn("goal", state.agents["resume_analysis"].input)
        self.assertNotIn("jobs", state.agents["research"].input)
        self.assertTrue(state.agents["research"].output["found"])
        self.assertIn(("coordinator", "completed"), events)

    def test_specialist_failure_does_not_prevent_other_agents(self):
        class FailingAgent:
            def run(self, agent_input):
                return day8.AgentResult(
                    "failed",
                    error="Search service unavailable.",
                )

        class SuccessfulAgent:
            def run(self, agent_input):
                return day8.AgentResult(
                    "completed",
                    output={"candidate_skills": ["Python"]},
                )

        client = make_client(
            [
                delegation_response(
                    [
                        {"agent": "job_search", "task": "Search sample jobs."},
                        {
                            "agent": "resume_analysis",
                            "task": "Report candidate skills.",
                        },
                    ]
                ),
                model_response(content="Report includes the specialist failure."),
            ]
        )

        report, state = day8.run_multi_agent(
            "Find jobs and summarize my skills.",
            client=client,
            agents={
                "job_search": FailingAgent(),
                "resume_analysis": SuccessfulAgent(),
            },
        )

        self.assertEqual(state.status, "completed_with_errors")
        self.assertEqual(state.agents["job_search"].status, "failed")
        self.assertEqual(state.agents["resume_analysis"].status, "completed")
        self.assertEqual(
            state.agents["resume_analysis"].output["candidate_skills"],
            ["Python"],
        )
        self.assertIn("Search service unavailable", state.errors[0])
        self.assertEqual(report, "Report includes the specialist failure.")

    def test_retryable_specialist_failure_is_retried_only_within_limit(self):
        class RetryOnceAgent:
            def __init__(self):
                self.calls = 0

            def run(self, agent_input):
                self.calls += 1
                if self.calls == 1:
                    return day8.AgentResult(
                        "failed",
                        error="Temporary failure.",
                        retryable=True,
                    )
                return day8.AgentResult(
                    "completed",
                    output={"retried": True},
                )

        retry_agent = RetryOnceAgent()
        client = make_client(
            [
                delegation_response(
                    [{"agent": "resume_analysis", "task": "Analyze profile."}]
                ),
                model_response(content="Completed after a bounded retry."),
            ]
        )

        _, state = day8.run_multi_agent(
            "Analyze my sample profile.",
            client=client,
            agents={"resume_analysis": retry_agent},
        )

        self.assertEqual(retry_agent.calls, 2)
        self.assertEqual(state.agents["resume_analysis"].attempts, 2)
        self.assertEqual(state.agents["resume_analysis"].status, "completed")

    def test_specialist_execution_cap_is_enforced(self):
        class SuccessfulAgent:
            def run(self, agent_input):
                return day8.AgentResult("completed", output={"ok": True})

        client = make_client(
            [
                delegation_response(
                    [
                        {"agent": "resume_analysis", "task": "Analyze profile."},
                        {"agent": "skill_gap", "task": "Find learning gaps."},
                    ]
                ),
                model_response(content="One agent was limited."),
            ]
        )
        with patch.object(day8, "MAX_SPECIALIST_EXECUTIONS", 1):
            _, state = day8.run_multi_agent(
                "Analyze profile and skill gaps.",
                client=client,
                agents={
                    "resume_analysis": SuccessfulAgent(),
                    "skill_gap": SuccessfulAgent(),
                },
            )

        self.assertEqual(state.specialist_execution_count, 1)
        self.assertEqual(state.agents["resume_analysis"].status, "completed")
        self.assertEqual(state.agents["skill_gap"].status, "failed")
        self.assertIn("execution limit", state.agents["skill_gap"].error)

    def test_coordinator_round_limit_is_enforced(self):
        client = make_client(
            [
                delegation_response(
                    [{"agent": "resume_analysis", "task": "Analyze profile."}]
                )
            ]
        )
        with patch.object(day8, "MAX_COORDINATOR_ROUNDS", 1):
            report, state = day8.run_multi_agent(
                "Analyze my profile.",
                client=client,
                agents={
                    "resume_analysis": day8.ResumeAnalysisAgent(),
                },
            )

        self.assertEqual(state.coordinator_rounds, 1)
        self.assertEqual(state.status, "completed_with_errors")
        self.assertIn("Maximum coordinator rounds reached", report)
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_final_report_api_failure_uses_grounded_fallback(self):
        client = make_client(
            [
                delegation_response(
                    [{"agent": "resume_analysis", "task": "Analyze profile."}]
                ),
                MockAPIError(),
            ]
        )

        report, state = day8.run_multi_agent(
            "Analyze my profile.",
            client=client,
            agents={
                "resume_analysis": day8.ResumeAnalysisAgent(),
            },
        )

        self.assertEqual(state.status, "completed_with_errors")
        self.assertIn("Structured result", report)
        self.assertIn("Final report API error", state.errors[-1])

    def test_empty_goals_and_invalid_retry_limits_are_rejected(self):
        for goal in ("", "  ", None):
            with self.subTest(goal=goal):
                report, state = day8.run_multi_agent(goal, client=make_client([]))
                self.assertIsNone(state)
                self.assertIn("non-empty", report)

        for retry_limit in (-1, True, day8.MAX_SPECIALIST_RETRIES + 1):
            with self.subTest(max_specialist_retries=retry_limit):
                report, state = day8.run_multi_agent(
                    "Analyze my profile.",
                    client=make_client([]),
                    max_specialist_retries=retry_limit,
                )
                self.assertIsNone(state)
                self.assertIn("max_specialist_retries", report)

    def test_shared_state_serializes_goal_selection_inputs_and_outputs(self):
        state = day8.SharedState("Find a job.")
        state.selected_agents = ["resume_analysis"]
        state.agents["resume_analysis"] = day8.AgentRecord(
            name="resume_analysis",
            status="completed",
            task="Summarize profile.",
            input={"candidate_profile": {"skills": ["Python"]}},
            output={"candidate_skills": ["Python"]},
            attempts=1,
        )

        serialized = state.as_dict()

        self.assertEqual(serialized["original_goal"], "Find a job.")
        self.assertEqual(serialized["selected_agents"], ["resume_analysis"])
        self.assertEqual(
            serialized["agents"]["resume_analysis"]["output"]["candidate_skills"],
            ["Python"],
        )


class DemoTests(unittest.TestCase):
    def test_offline_demo_runs_multiple_agents_without_groq(self):
        report, state = day8._run_demo()

        self.assertEqual(state.status, "completed")
        self.assertEqual(len(state.selected_agents), 4)
        self.assertTrue(state.agents["job_search"].output["fictional_sample_data"])
        self.assertEqual(state.agents["research"].output["available"], False)
        self.assertIn("Career analysis for", report)


if __name__ == "__main__":
    unittest.main()
