import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

import day3
import day4

load_env = load_dotenv()

MODEL = day3.MODEL
MAX_WORKFLOW_STEPS = 12
DEFAULT_HISTORY_LIMIT = day4.DEFAULT_HISTORY_LIMIT
DEFAULT_MEMORY_FILE = day4.DEFAULT_MEMORY_FILE
SYSTEM_PROMPT = day3.SYSTEM_PROMPT

TASK_STATUSES = {"pending", "completed", "failed"}
JOB_ID_PLACEHOLDER = "$job_ids"

PLANNING_SYSTEM_PROMPT = """You create a small, ordered CareerPilot AI workflow.
Return only a valid JSON object with a "tasks" array.
Every task must contain "id", "description", "tool_name", and "arguments".
Allowed tools:
- search_jobs: arguments {"skill": string, "role": string}
- filter_jobs_by_location: arguments {"location": string}
- get_candidate_profile: arguments {}
- calculate_skill_match: arguments {"job_id": string}

Use an empty string for an unspecified optional skill, role, or location.
Use "$job_ids" as the job_id only when the plan must calculate matches for
job IDs discovered by earlier search or location tasks.
Do not include tools other than the four allowed tools.
Do not invent job IDs or job listings. Return at most 8 tasks."""

REFLECTION_SYSTEM_PROMPT = """You summarize a completed CareerPilot workflow.
Only use the supplied task statuses and actual tool results.
Do not invent jobs, candidate skills, match percentages, or missing skills.
Return only a JSON object if JSON is requested."""

FINAL_SYSTEM_PROMPT = """You are CareerPilot AI. Write a useful career report
from the supplied workflow state. Use only actual tool results and task
statuses. Do not invent jobs, candidate skills, match percentages, missing
skills, or company details. Clearly distinguish completed and incomplete tasks.
The job listings and candidate profile are fictional sample data."""


class WorkflowState:
    """Track tasks, actual tool results, progress, and reflection."""

    def __init__(self, session_id, user_request, max_steps=MAX_WORKFLOW_STEPS):
        self.session_id = session_id
        self.user_request = user_request
        self.max_steps = max_steps
        self.tasks = []
        self.tool_results = []
        self.step_count = 0
        self.job_ids = []

    def add_task(self, task_id, description, tool_name, arguments):
        self.tasks.append(
            {
                "id": task_id,
                "description": description,
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "pending",
                "result": None,
                "error": None,
            }
        )

    def get_task(self, task_id):
        return next(
            (task for task in self.tasks if task["id"] == task_id),
            None,
        )

    def progress(self):
        counts = {
            status: sum(
                1 for task in self.tasks if task["status"] == status
            )
            for status in TASK_STATUSES
        }
        return {
            "session_id": self.session_id,
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "counts": counts,
            "tasks": [
                {
                    "id": task["id"],
                    "description": task["description"],
                    "tool_name": task["tool_name"],
                    "status": task["status"],
                    "error": task["error"],
                }
                for task in self.tasks
            ],
        }


def _extract_json_object(text):
    """Extract a JSON object from plain text or a Markdown code fence."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The model returned an empty response.")

    stripped = text.strip()
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        stripped,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        stripped = fenced.group(1)
    else:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            stripped = stripped[start:end + 1]

    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("The model response must be a JSON object.")
    return parsed


def _normalize_plan_arguments(tool_name, arguments):
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ValueError("Task arguments must be a JSON object.")
    if not all(isinstance(name, str) for name in arguments):
        raise ValueError("Task argument names must be strings.")
    if not all(isinstance(value, str) for value in arguments.values()):
        raise ValueError("Task argument values must be strings.")

    allowed = day3.TOOL_ARGUMENTS[tool_name]
    supplied = set(arguments)
    unexpected = supplied - allowed
    if unexpected:
        raise ValueError(
            "Unexpected arguments for {}: {}".format(
                tool_name,
                ", ".join(sorted(unexpected)),
            )
        )

    missing = day3.REQUIRED_ARGUMENTS[tool_name] - supplied
    if missing:
        raise ValueError(
            "Missing required arguments for {}: {}".format(
                tool_name,
                ", ".join(sorted(missing)),
            )
        )

    normalized = dict(arguments)
    if tool_name == "search_jobs":
        normalized.setdefault("skill", "")
        normalized.setdefault("role", "")
    elif tool_name == "filter_jobs_by_location":
        normalized.setdefault("location", "")
    elif tool_name == "get_candidate_profile":
        normalized = {}
    elif tool_name == "calculate_skill_match":
        normalized["job_id"] = arguments["job_id"].strip()
        if not normalized["job_id"]:
            raise ValueError("calculate_skill_match job_id cannot be empty.")
    return normalized


def validate_task_plan(plan):
    """Validate and normalize a model-generated workflow plan."""
    if not isinstance(plan, dict):
        raise ValueError("The plan must be a JSON object.")

    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("The plan must contain a non-empty tasks array.")
    if len(tasks) > 8:
        raise ValueError("The plan cannot contain more than 8 tasks.")

    normalized_tasks = []
    seen_ids = set()
    for index, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            raise ValueError("Every task must be a JSON object.")

        task_id = task.get("id")
        description = task.get("description")
        tool_name = task.get("tool_name")
        arguments = task.get("arguments")

        if not isinstance(task_id, str) or not task_id.strip():
            task_id = "task-{}".format(index)
        task_id = task_id.strip()
        if task_id in seen_ids:
            raise ValueError("Task IDs must be unique.")
        seen_ids.add(task_id)

        if not isinstance(description, str) or not description.strip():
            raise ValueError("Every task must have a description.")
        if not isinstance(tool_name, str) or tool_name not in day3.TOOL_FUNCTIONS:
            raise ValueError("The plan contains an unknown tool name.")

        normalized_arguments = _normalize_plan_arguments(tool_name, arguments)
        if (
            tool_name == "calculate_skill_match"
            and normalized_arguments["job_id"] != JOB_ID_PLACEHOLDER
            and not re.fullmatch(r"JOB-[A-Z0-9-]+", normalized_arguments["job_id"])
        ):
            raise ValueError(
                "calculate_skill_match job_id must be a job ID or $job_ids."
            )

        normalized_tasks.append(
            {
                "id": task_id,
                "description": description.strip(),
                "tool_name": tool_name,
                "arguments": normalized_arguments,
            }
        )

    return {"tasks": normalized_tasks}


def create_plan(client, user_request):
    """Ask Groq for a structured plan and validate it before use."""
    if not isinstance(user_request, str) or not user_request.strip():
        return None, "Please enter a non-empty career request."

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": user_request.strip()},
            ],
        )
    except APIError as error:
        return None, "Groq API error while planning: {}".format(error)

    try:
        if not response.choices:
            raise ValueError("Groq returned no planning choices.")
        content = response.choices[0].message.content
        parsed = _extract_json_object(content)
        return validate_task_plan(parsed), None
    except (AttributeError, IndexError, KeyError, json.JSONDecodeError, ValueError) as error:
        return None, "Malformed or invalid workflow plan: {}".format(error)


def print_progress(state, line=None):
    """Print a small workflow progress view."""
    if line:
        print("  {}".format(line))
    progress = state.progress()
    counts = progress["counts"]
    print(
        "Workflow progress: "
        "pending={pending}, completed={completed}, failed={failed}, "
        "steps={step_count}/{max_steps}".format(
            pending=counts["pending"],
            completed=counts["completed"],
            failed=counts["failed"],
            step_count=progress["step_count"],
            max_steps=progress["max_steps"],
        )
    )


def _extract_job_ids(result):
    if not isinstance(result, list):
        return []
    ids = []
    for item in result:
        if isinstance(item, dict) and isinstance(item.get("job_id"), str):
            ids.append(item["job_id"])
    return ids


def _update_discovered_job_ids(state, tool_name, result):
    if tool_name not in {"search_jobs", "filter_jobs_by_location"}:
        return
    discovered = _extract_job_ids(result)
    if not discovered:
        state.job_ids = []
        return

    if not state.job_ids:
        state.job_ids = list(dict.fromkeys(discovered))
    else:
        existing = set(state.job_ids)
        state.job_ids = [
            job_id
            for job_id in dict.fromkeys(discovered)
            if job_id in existing
        ]


def execute_task(state, task, progress_callback=None):
    """Execute one validated task and store its actual result."""
    if task["status"] != "pending":
        return
    if state.step_count >= state.max_steps:
        task["status"] = "failed"
        task["error"] = "Maximum workflow steps reached."
        if progress_callback:
            progress_callback(state, "{} failed: {}".format(task["id"], task["error"]))
        return

    tool_name = task["tool_name"]
    arguments = dict(task["arguments"])

    if tool_name == "calculate_skill_match" and arguments["job_id"] == JOB_ID_PLACEHOLDER:
        if not state.job_ids:
            task["status"] = "failed"
            task["error"] = "No actual job IDs were available from earlier job tasks."
            if progress_callback:
                progress_callback(state, "{} failed: {}".format(task["id"], task["error"]))
            return

        results = []
        any_tool_error = False
        limit_reached_before_remaining_job = False
        for job_id in state.job_ids:
            if state.step_count >= state.max_steps:
                limit_reached_before_remaining_job = True
                break

            state.step_count += 1
            result = day3.execute_tool(
                "calculate_skill_match",
                json.dumps({"job_id": job_id}),
            )
            if isinstance(result, dict) and "error" in result:
                any_tool_error = True
            state.tool_results.append(
                {
                    "task_id": task["id"],
                    "tool_name": "calculate_skill_match",
                    "arguments": {"job_id": job_id},
                    "result": result,
                }
            )
            results.append(result)

        task["result"] = results
        if (
            len(results) == len(state.job_ids)
            and not any_tool_error
            and not limit_reached_before_remaining_job
        ):
            task["status"] = "completed"
        else:
            task["status"] = "failed"
            if limit_reached_before_remaining_job:
                task["error"] = "Maximum workflow steps reached before all skill matches completed."
            elif any_tool_error:
                task["error"] = "Some skill matches could not be completed."
            else:
                task["error"] = "Maximum workflow steps reached."
        if progress_callback:
            progress_callback(
                state,
                "{} {}".format(task["id"], task["status"]),
            )
        return

    state.step_count += 1
    result = day3.execute_tool(tool_name, json.dumps(arguments))
    task["result"] = result
    state.tool_results.append(
        {
            "task_id": task["id"],
            "tool_name": tool_name,
            "arguments": arguments,
            "result": result,
        }
    )

    if isinstance(result, dict) and "error" in result:
        task["status"] = "failed"
        task["error"] = result["error"]
    else:
        task["status"] = "completed"
        _update_discovered_job_ids(state, tool_name, result)

    if progress_callback:
        progress_callback(
            state,
            "{} {}".format(task["id"], task["status"]),
        )


def execute_workflow(state, progress_callback=None):
    """Execute all pending tasks sequentially and stop at the step limit."""
    for task in state.tasks:
        execute_task(state, task, progress_callback)
        if state.step_count >= state.max_steps:
            for remaining_task in state.tasks:
                if remaining_task["status"] == "pending":
                    remaining_task["status"] = "failed"
                    remaining_task["error"] = "Maximum workflow steps reached."
            break
    return state


def reflect_on_results(state):
    """Build a grounded reflection from task statuses and actual tool results."""
    completed = [task for task in state.tasks if task["status"] == "completed"]
    failed = [task for task in state.tasks if task["status"] == "failed"]
    pending = [task for task in state.tasks if task["status"] == "pending"]

    missing_skills = []
    matched_jobs = []
    for tool_result in state.tool_results:
        result = tool_result["result"]
        if isinstance(result, dict):
            if "missing_skills" in result:
                job_id = result.get("job_id")
                if isinstance(job_id, str):
                    matched_jobs.append(job_id)
                for skill in result["missing_skills"]:
                    if isinstance(skill, str) and skill not in missing_skills:
                        missing_skills.append(skill)
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict) and isinstance(item.get("missing_skills"), list):
                    job_id = item.get("job_id")
                    if isinstance(job_id, str) and job_id not in matched_jobs:
                        matched_jobs.append(job_id)
                    for skill in item["missing_skills"]:
                        if isinstance(skill, str) and skill not in missing_skills:
                            missing_skills.append(skill)

    incomplete = [
        {
            "id": task["id"],
            "description": task["description"],
            "status": task["status"],
            "reason": task["error"] or "Task was not completed.",
        }
        for task in failed + pending
    ]

    return {
        "completed_count": len(completed),
        "failed_count": len(failed),
        "pending_count": len(pending),
        "incomplete_tasks": incomplete,
        "missing_skills": missing_skills,
        "matched_job_ids": list(dict.fromkeys(matched_jobs)),
        "all_tasks_completed": not incomplete,
    }


def _fallback_final_response(state, reflection):
    """Create a concise report without inventing unavailable details."""
    lines = [
        "CareerPilot Day 5 workflow report",
        "",
        "Completed tasks: {}.".format(reflection["completed_count"]),
        "Incomplete tasks: {}.".format(
            reflection["failed_count"] + reflection["pending_count"]
        ),
    ]

    for task in state.tasks:
        lines.append(
            "- {} [{}]: {}".format(
                task["description"],
                task["status"],
                task["error"] or "Actual tool result recorded.",
            )
        )

    if reflection["matched_job_ids"]:
        lines.append(
            "Job IDs with skill-match results: {}.".format(
                ", ".join(reflection["matched_job_ids"])
            )
        )
    if reflection["missing_skills"]:
        lines.append(
            "Missing skills reported by the tools: {}.".format(
                ", ".join(reflection["missing_skills"])
            )
        )
    if reflection["incomplete_tasks"]:
        lines.append(
            "Incomplete task details: {}".format(
                json.dumps(reflection["incomplete_tasks"])
            )
        )
    return "\n".join(lines)


def generate_final_response(client, state, reflection):
    """Ask Groq to explain only the actual workflow state and results."""
    prompt_payload = json.dumps(
        {
            "user_request": state.user_request,
            "progress": state.progress(),
            "tool_results": state.tool_results,
            "reflection": reflection,
        },
        ensure_ascii=False,
    )
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": FINAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_payload},
            ],
        )
        if not response.choices:
            raise ValueError("Groq returned no final-response choices.")
        answer = response.choices[0].message.content
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Groq returned an empty final response.")
        return answer.strip()
    except (APIError, AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        return _fallback_final_response(state, reflection)


def run_workflow(
    store,
    session_id,
    user_request,
    client=None,
    max_steps=MAX_WORKFLOW_STEPS,
    max_messages=DEFAULT_HISTORY_LIMIT,
    progress_callback=None,
):
    """Run plan-execute-reflect-finalize and persist the completed interaction."""
    if not isinstance(user_request, str) or not user_request.strip():
        return "Please enter a non-empty career request.", [], None
    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps < 1
        or max_steps > MAX_WORKFLOW_STEPS
    ):
        return (
            "The maximum workflow step count must be between 1 and {}.".format(
                MAX_WORKFLOW_STEPS
            ),
            [],
            None,
        )

    try:
        prior_messages = store.get_messages(session_id)
        conversation = day4.trim_history(prior_messages, max_messages)
    except (KeyError, ValueError) as error:
        return "Invalid session: {}".format(error), [], None

    if not os.getenv("GROQ_API_KEY") and client is None:
        return "GROQ_API_KEY is missing. Add it to your .env file.", [], None

    if client is None:
        try:
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        except APIError as error:
            return "Groq API error: {}".format(error), [], None

    state = WorkflowState(session_id, user_request.strip(), max_steps=max_steps)
    conversation.append(
        {"role": "user", "content": user_request.strip()}
    )

    plan, planning_error = create_plan(client, user_request)
    if planning_error:
        answer = planning_error
        conversation.append(
            {"role": "assistant", "content": answer}
        )
        try:
            store.save_messages(
                session_id,
                conversation,
                max_messages=max_messages,
            )
        except (OSError, ValueError, KeyError) as error:
            answer = "{} Conversation could not be saved: {}".format(answer, error)
        return answer, [], state

    for task in plan["tasks"]:
        state.add_task(
            task["id"],
            task["description"],
            task["tool_name"],
            task["arguments"],
        )

    print_progress(state, "Plan created")
    execute_workflow(state, progress_callback=progress_callback)
    print_progress(state, "Task execution complete")

    reflection = reflect_on_results(state)
    print_progress(state, "Reflection complete")

    answer = generate_final_response(client, state, reflection)
    conversation.append(
        {"role": "assistant", "content": answer}
    )
    try:
        store.save_messages(
            session_id,
            conversation,
            max_messages=max_messages,
        )
    except (OSError, ValueError, KeyError) as error:
        answer = "{} Conversation could not be saved: {}".format(answer, error)

    used_tools = [
        task["tool_name"]
        for task in state.tasks
        if task["status"] in {"completed", "failed"}
    ]
    return answer, used_tools, state


DEMO_REQUEST = (
    "Find remote AI Engineer jobs, compare my skills with them, "
    "identify my skill gaps, and suggest what I should learn next."
)


def _positive_integer(value):
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer")
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run CareerPilot AI's Day 5 plan-execute-reflect workflow."
    )
    parser.add_argument(
        "--session-id",
        help="Continue an existing conversation session.",
    )
    parser.add_argument(
        "--memory-file",
        type=Path,
        default=DEFAULT_MEMORY_FILE,
        help="Path to the local JSON conversation store.",
    )
    parser.add_argument(
        "--history-limit",
        type=_positive_integer,
        default=DEFAULT_HISTORY_LIMIT,
        help="Target number of prior history messages.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the documented Day 5 workflow request.",
    )
    args = parser.parse_args(argv)

    store = day4.ConversationStore(args.memory_file)
    if store.load_warning:
        print("Memory warning: {}".format(store.load_warning), file=sys.stderr)

    try:
        if args.session_id is not None:
            session_id = args.session_id
            store.get_messages(session_id)
        else:
            session_id = store.create_session()
    except (ValueError, KeyError, OSError) as error:
        print("Could not start workflow session: {}".format(error), file=sys.stderr)
        return 1

    print("Session ID: {}".format(session_id))

    if args.demo:
        request = DEMO_REQUEST
        print("\nUser: {}".format(request))
    else:
        try:
            request = input(
                "\nWhat career goal or workflow would you like to plan? "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nWorkflow ended.")
            return 0

    answer, used_tools, state = run_workflow(
        store,
        session_id,
        request,
        max_messages=args.history_limit,
        progress_callback=print_progress,
    )
    if used_tools:
        print("Tools used: {}".format(", ".join(used_tools)))
    print("\nCareerPilot AI:\n{}".format(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
