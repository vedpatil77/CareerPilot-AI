import argparse
import copy
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

import day2
import day3
import day4

load_dotenv()

MODEL = day3.MODEL
MAX_EXECUTION_STEPS = 12
MAX_RETRIES = 2
MAX_AGENT_ROUNDS = 20
MAX_TOOL_CALLS_PER_RESPONSE = 5
DEFAULT_MEMORY_FILE = day4.DEFAULT_MEMORY_FILE
DEFAULT_HISTORY_LIMIT = day4.DEFAULT_HISTORY_LIMIT

AGENT_SYSTEM_PROMPT = """You are CareerPilot AI, an autonomous career assistant.
Work toward the user's goal one decision at a time. Inspect the goal, current
plan, remaining objectives, and observations before selecting the next action.
Use only the supplied tools. You may update the plan based on actual results,
skip unnecessary actions, and retry a recoverable failed action only when the
state shows retries remain. Call finish_goal with goal_complete=true only when
the requested work is complete; otherwise use goal_complete=false and explain
remaining objectives. Never invent jobs, candidate facts, RAG results, or tool
outcomes. Never run shell commands, arbitrary code, job applications, or
external account actions. Career job data and candidate profile are fictional.
"""

_INTERNAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "update_plan",
            "description": (
                "Set or revise the short list of objectives for the current goal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "objectives": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Remaining objectives in the current plan.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why this plan update is useful.",
                    },
                },
                "required": ["objectives", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_goal",
            "description": (
                "Report whether the user's goal is complete and provide a "
                "grounded summary with any remaining objectives."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "goal_complete": {"type": "boolean"},
                    "summary": {"type": "string"},
                    "remaining_objectives": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "goal_complete",
                    "summary",
                    "remaining_objectives",
                ],
                "additionalProperties": False,
            },
        },
    },
]

_RAG_TOOL = {
    "type": "function",
    "function": {
        "name": "retrieve_career_documents",
        "description": (
            "Search indexed local career documents and return relevant "
            "passages with filenames and similarity scores."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Question to search for in local documents.",
                }
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
}


def build_tool_schemas(include_rag=False):
    """Combine the existing Day 2/3 schemas with bounded Day 7 controls."""
    schemas = []
    seen = set()
    for tool in day2.TOOLS + day3.TOOLS:
        name = tool["function"]["name"]
        if name not in seen:
            schemas.append(copy.deepcopy(tool))
            seen.add(name)
    if include_rag:
        schemas.append(copy.deepcopy(_RAG_TOOL))
    schemas.extend(copy.deepcopy(_INTERNAL_TOOLS))
    return schemas


def _tool_allowlist(rag_store=None):
    tools = dict(day2.TOOL_FUNCTIONS)
    tools.update(day3.TOOL_FUNCTIONS)
    tools["update_plan"] = None
    tools["finish_goal"] = None
    if rag_store is not None:
        tools["retrieve_career_documents"] = rag_store
    return tools


class GoalState:
    """Track a goal, current status, observations, actions, and remaining work."""

    def __init__(self, goal, session_id, max_steps=MAX_EXECUTION_STEPS):
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("Goal must be a non-empty string.")
        if (
            not isinstance(max_steps, int)
            or isinstance(max_steps, bool)
            or max_steps < 1
            or max_steps > MAX_EXECUTION_STEPS
        ):
            raise ValueError(
                "max_steps must be between 1 and {}.".format(
                    MAX_EXECUTION_STEPS
                )
            )
        self.original_goal = goal.strip()
        self.session_id = session_id
        self.status = "running"
        self.max_steps = max_steps
        self.step_count = 0
        self.round_count = 0
        self.execution_history = []
        self.completed_actions = []
        self.remaining_objectives = []
        self.current_plan = []
        self.observations = []
        self.retry_counts = {}
        self.stop_reason = None
        self.final_outcome = None

    def snapshot(self):
        return {
            "original_goal": self.original_goal,
            "status": self.status,
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "round_count": self.round_count,
            "remaining_objectives": list(self.remaining_objectives),
            "current_plan": list(self.current_plan),
            "completed_actions": list(self.completed_actions),
            "recent_observations": self.observations[-8:],
            "retry_counts": dict(self.retry_counts),
            "stop_reason": self.stop_reason,
        }


def _parse_arguments(raw_arguments):
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return None, "Tool arguments are not valid JSON."
    else:
        arguments = raw_arguments
    if not isinstance(arguments, dict):
        return None, "Tool arguments must be a JSON object."
    if not all(isinstance(key, str) for key in arguments):
        return None, "Tool argument names must be strings."
    return arguments, None


def _validate_arguments(tool_name, arguments, rag_store=None):
    if not isinstance(tool_name, str) or not tool_name.strip():
        return "Tool name must be a non-empty string."

    expected_arguments = {
        "search_jobs": ({"skill", "role"}, set()),
        "get_all_jobs": (set(), set()),
        "count_jobs": (set(), set()),
        "filter_jobs_by_location": ({"location"}, set()),
        "get_candidate_profile": (set(), set()),
        "calculate_skill_match": ({"job_id"}, {"job_id"}),
        "retrieve_career_documents": ({"question"}, {"question"}),
        "update_plan": ({"objectives", "reason"}, {"objectives", "reason"}),
        "finish_goal": (
            {"goal_complete", "summary", "remaining_objectives"},
            {"goal_complete", "summary", "remaining_objectives"},
        ),
    }
    if tool_name not in expected_arguments:
        return "Unknown tool name."
    if tool_name == "retrieve_career_documents" and rag_store is None:
        return "Local RAG retrieval is not enabled for this session."

    allowed, required = expected_arguments[tool_name]
    supplied = set(arguments)
    unexpected = supplied - allowed
    missing = required - supplied
    if unexpected:
        return "Unexpected tool arguments: {}.".format(
            ", ".join(sorted(unexpected))
        )
    if missing:
        return "Missing required tool arguments: {}.".format(
            ", ".join(sorted(missing))
        )

    if tool_name in {
        "search_jobs",
        "filter_jobs_by_location",
        "calculate_skill_match",
        "retrieve_career_documents",
    } and not all(isinstance(value, str) for value in arguments.values()):
        return "Tool arguments must contain strings."
    if tool_name == "search_jobs":
        if not isinstance(arguments.get("skill", ""), str) or not isinstance(
            arguments.get("role", ""), str
        ):
            return "Search filters must be strings."
    if tool_name == "calculate_skill_match" and not arguments["job_id"].strip():
        return "job_id must be a non-empty string."
    if tool_name == "retrieve_career_documents" and not arguments["question"].strip():
        return "question must be a non-empty string."
    if tool_name == "update_plan":
        if not isinstance(arguments["objectives"], list) or not all(
            isinstance(item, str) and item.strip()
            for item in arguments["objectives"]
        ):
            return "objectives must be a list of non-empty strings."
        if len(arguments["objectives"]) > 10:
            return "A plan cannot contain more than 10 objectives."
        if not isinstance(arguments["reason"], str):
            return "Plan update reason must be a string."
    if tool_name == "finish_goal":
        if not isinstance(arguments["goal_complete"], bool):
            return "goal_complete must be a boolean."
        if not isinstance(arguments["summary"], str) or not arguments["summary"].strip():
            return "summary must be a non-empty string."
        if not isinstance(arguments["remaining_objectives"], list) or not all(
            isinstance(item, str) and item.strip()
            for item in arguments["remaining_objectives"]
        ):
            return "remaining_objectives must be a list of non-empty strings."
        if arguments["goal_complete"] and arguments["remaining_objectives"]:
            return "A completed goal cannot have remaining objectives."
    return None


def _retry_key(tool_name, arguments):
    return "{}:{}".format(
        tool_name,
        json.dumps(arguments, sort_keys=True, separators=(",", ":")),
    )


def _execute_existing_tool(tool_name, arguments):
    """Dispatch Day 3 tools to Day 3 and Day 2-only tools to Day 2."""
    if tool_name in day3.TOOL_FUNCTIONS:
        return day3.execute_tool(tool_name, arguments)
    return day2.execute_tool(tool_name, arguments)


def _record_rejected_action(state, tool_name, arguments, error):
    result = {"error": error, "retryable": False}
    state.execution_history.append(
        {
            "step": state.step_count,
            "tool_name": tool_name,
            "arguments": copy.deepcopy(arguments),
            "result": copy.deepcopy(result),
            "status": "failed",
        }
    )
    state.observations.append(
        {"tool": tool_name, "result": copy.deepcopy(result)}
    )
    return result


def execute_action(state, tool_name, raw_arguments, rag_store=None, max_retries=MAX_RETRIES):
    """Validate and execute one allowlisted tool or update internal goal state."""
    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
        or max_retries > MAX_RETRIES
    ):
        return _record_rejected_action(
            state,
            tool_name,
            raw_arguments,
            "max_retries must be between 0 and {}.".format(MAX_RETRIES),
        )
    if state.status != "running":
        return _record_rejected_action(
            state,
            tool_name,
            raw_arguments,
            "Cannot execute actions after the goal reaches a terminal state.",
        )

    arguments, parse_error = _parse_arguments(raw_arguments)
    if parse_error:
        return _record_rejected_action(state, tool_name, raw_arguments, parse_error)

    validation_error = _validate_arguments(tool_name, arguments, rag_store)
    if validation_error:
        return _record_rejected_action(state, tool_name, arguments, validation_error)

    if tool_name == "search_jobs":
        arguments.setdefault("skill", "")
        arguments.setdefault("role", "")
    elif tool_name == "filter_jobs_by_location":
        arguments.setdefault("location", "")

    if tool_name == "update_plan":
        objectives = [item.strip() for item in arguments["objectives"]]
        state.current_plan = objectives
        state.remaining_objectives = list(objectives)
        result = {
            "updated": True,
            "objectives": objectives,
            "reason": arguments["reason"].strip(),
        }
        state.observations.append(
            {"tool": tool_name, "result": result}
        )
        return result

    if tool_name == "finish_goal":
        state.remaining_objectives = [
            item.strip() for item in arguments["remaining_objectives"]
        ]
        state.final_outcome = arguments["summary"].strip()
        state.status = "completed" if arguments["goal_complete"] else "stopped"
        state.stop_reason = (
            "Goal reported complete by the agent."
            if state.status == "completed"
            else "Agent reported remaining objectives."
        )
        result = {
            "status": state.status,
            "summary": state.final_outcome,
            "remaining_objectives": list(state.remaining_objectives),
        }
        state.observations.append(
            {"tool": tool_name, "result": result}
        )
        return result

    retry_key = _retry_key(tool_name, arguments)
    failed_attempts = state.retry_counts.get(retry_key, 0)
    if failed_attempts > max_retries:
        return _record_rejected_action(
            state,
            tool_name,
            arguments,
            "Retry limit reached for this exact action.",
        )
    if state.step_count >= state.max_steps:
        state.status = "stopped"
        state.stop_reason = "Maximum execution steps reached."
        return _record_rejected_action(
            state,
            tool_name,
            arguments,
            state.stop_reason,
        )

    state.step_count += 1
    try:
        if tool_name == "retrieve_career_documents":
            result = rag_store.search(arguments["question"])
            if not isinstance(result, list):
                result = {"error": "RAG retriever returned an invalid result."}
        else:
            result = _execute_existing_tool(tool_name, arguments)
    except (OSError, RuntimeError, ValueError) as error:
        result = {"error": str(error), "retryable": True}

    failed = isinstance(result, dict) and "error" in result
    if failed and result.get("retryable", True):
        state.retry_counts[retry_key] = failed_attempts + 1
        if state.retry_counts[retry_key] > max_retries:
            result["retryable"] = False
            result["error"] = "Retry limit reached: {}".format(result["error"])
    elif failed:
        result["retryable"] = False

    state.execution_history.append(
        {
            "step": state.step_count,
            "tool_name": tool_name,
            "arguments": copy.deepcopy(arguments),
            "result": copy.deepcopy(result),
            "status": "failed" if failed else "completed",
        }
    )
    state.observations.append(
        {
            "step": state.step_count,
            "tool": tool_name,
            "result": copy.deepcopy(result),
        }
    )
    if not failed:
        state.completed_actions.append(
            {
                "tool_name": tool_name,
                "arguments": copy.deepcopy(arguments),
            }
        )
        if tool_name in {"search_jobs", "filter_jobs_by_location"}:
            if isinstance(result, list) and not result:
                state.remaining_objectives = [
                    objective
                    for objective in state.remaining_objectives
                    if "job" not in objective.casefold()
                ]
    return result


def _tool_schemas_for(rag_store):
    return build_tool_schemas(include_rag=rag_store is not None)


def _tool_response_message(response):
    try:
        if not response.choices:
            return None, None
        message = response.choices[0].message
        payload = message.model_dump(exclude_none=True)
        if not isinstance(payload, dict) or payload.get("role") != "assistant":
            return None, None
        tool_calls = payload.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            return None, None
        return message, payload
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None, None


def _validate_tool_calls(tool_calls, allowlist):
    if len(tool_calls) > MAX_TOOL_CALLS_PER_RESPONSE:
        return None, "Too many tool calls in one response."
    validated = []
    seen_ids = set()
    for call in tool_calls:
        try:
            call_id = call["id"]
            function = call["function"]
            name = function["name"]
            arguments = function["arguments"]
        except (KeyError, TypeError):
            return None, "Groq returned a malformed tool call."
        if not isinstance(call_id, str) or not call_id or call_id in seen_ids:
            return None, "Groq returned a missing or duplicate tool-call ID."
        seen_ids.add(call_id)
        if not isinstance(name, str) or not name.strip():
            return None, "Groq returned a tool call without a valid non-empty name."
        if name not in allowlist:
            validated.append(
                (call_id, name, arguments, {"error": "Unknown tool name.", "retryable": False})
            )
            continue
        parsed, parse_error = _parse_arguments(arguments)
        if parse_error:
            result = {"error": parse_error, "retryable": False}
        else:
            result = None
        validated.append((call_id, name, arguments, result))
    return validated, None


def _record_assistant_tool_turn(conversation, payload, validated_calls, state, rag_store, max_retries):
    conversation.append(payload)
    for call_id, name, arguments, prevalidated_result in validated_calls:
        if state.status != "running":
            result = {
                "error": "Goal already reached a terminal state.",
                "retryable": False,
            }
        elif prevalidated_result is not None:
            result = prevalidated_result
            _record_rejected_action(
                state,
                name,
                arguments,
                result["error"],
            )
        else:
            result = execute_action(
                state,
                name,
                arguments,
                rag_store=rag_store,
                max_retries=max_retries,
            )
        conversation.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(result, ensure_ascii=False),
            }
        )
    return conversation


def _state_system_message(state, allowlist):
    snapshot = state.snapshot()
    return (
        AGENT_SYSTEM_PROMPT
        + "\n\nCurrent state (JSON):\n"
        + json.dumps(snapshot, ensure_ascii=False)
        + "\n\nAvailable tool names:\n"
        + ", ".join(sorted(allowlist))
    )


def _fallback_summary(state, reason):
    lines = [
        "Goal: {}".format(state.original_goal),
        "Status: {}".format(state.status),
        "Stop reason: {}".format(reason),
        "Completed actions: {}".format(len(state.completed_actions)),
    ]
    if state.final_outcome:
        lines.append("Outcome: {}".format(state.final_outcome))
    if state.remaining_objectives:
        lines.append(
            "Remaining objectives: {}".format(
                "; ".join(state.remaining_objectives)
            )
        )
    for item in state.execution_history:
        lines.append(
            "- {} [{}]: {}".format(
                item["tool_name"],
                item["status"],
                json.dumps(item["result"], ensure_ascii=False),
            )
        )
    return "\n".join(lines)


def _save_completed_turn(store, session_id, conversation, state, final_text, max_messages):
    state_record = {
        "day7_goal_state": state.snapshot(),
        "execution_history": state.execution_history,
        "observations": state.observations,
        "final_outcome": state.final_outcome,
        "stop_reason": state.stop_reason,
    }
    saved_answer = final_text + "\n\n[Day 7 state]\n" + json.dumps(
        state_record,
        ensure_ascii=False,
    )
    conversation.append({"role": "assistant", "content": saved_answer})
    try:
        store.save_messages(
            session_id,
            conversation,
            max_messages=max_messages,
        )
        return final_text
    except (OSError, ValueError, KeyError) as error:
        return "{}\n\nConversation persistence failed: {}".format(final_text, error)


def run_autonomous_agent(
    goal,
    store,
    session_id,
    client=None,
    rag_store=None,
    max_steps=MAX_EXECUTION_STEPS,
    max_retries=MAX_RETRIES,
    max_rounds=MAX_AGENT_ROUNDS,
    max_messages=DEFAULT_HISTORY_LIMIT,
    progress_callback=None,
):
    """Observe, decide, act, and repeat until completion or a safety limit."""
    if not isinstance(goal, str) or not goal.strip():
        return "Please enter a non-empty goal.", None
    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps < 1
        or max_steps > MAX_EXECUTION_STEPS
    ):
        return (
            "max_steps must be between 1 and {}.".format(MAX_EXECUTION_STEPS),
            None,
        )
    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
        or max_retries > MAX_RETRIES
    ):
        return "max_retries must be between 0 and {}.".format(MAX_RETRIES), None
    if (
        not isinstance(max_rounds, int)
        or isinstance(max_rounds, bool)
        or max_rounds < 1
        or max_rounds > MAX_AGENT_ROUNDS
    ):
        return "max_rounds must be between 1 and {}.".format(MAX_AGENT_ROUNDS), None

    try:
        conversation = day4.trim_history(
            store.get_messages(session_id),
            max_messages,
        )
    except (KeyError, ValueError) as error:
        return "Invalid session: {}".format(error), None

    if client is None:
        if not os.getenv("GROQ_API_KEY"):
            return "GROQ_API_KEY is missing. Add it to your .env file.", None
        try:
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        except APIError as error:
            return "Groq API error: {}".format(error), None

    state = GoalState(goal, session_id, max_steps=max_steps)
    allowlist = _tool_allowlist(rag_store)
    schemas = _tool_schemas_for(rag_store)
    conversation.append({"role": "user", "content": state.original_goal})

    for round_number in range(max_rounds):
        if state.status != "running":
            break

        state.round_count = round_number + 1
        request_messages = [
            {
                "role": "system",
                "content": _state_system_message(state, allowlist),
            },
            *conversation,
        ]
        if progress_callback:
            progress_callback(
                "observe",
                state.snapshot(),
            )
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=request_messages,
                tools=schemas,
                tool_choice="auto",
            )
        except APIError as error:
            state.status = "stopped"
            state.stop_reason = "Groq API error: {}".format(error)
            break

        message, payload = _tool_response_message(response)
        if message is None:
            state.status = "stopped"
            state.stop_reason = "Groq returned a malformed response."
            break

        tool_calls = payload.get("tool_calls", [])
        if not tool_calls:
            content = payload.get("content")
            state.status = "stopped"
            state.stop_reason = (
                "Model ended without calling finish_goal."
                if isinstance(content, str) and content.strip()
                else "Model returned an empty response."
            )
            if isinstance(content, str) and content.strip():
                state.final_outcome = content.strip()
            break

        validated_calls, validation_error = _validate_tool_calls(
            tool_calls,
            allowlist,
        )
        if validation_error:
            state.status = "stopped"
            state.stop_reason = validation_error
            break

        if progress_callback:
            progress_callback(
                "decide",
                {
                    "round": state.round_count,
                    "calls": [
                        {"tool": name, "call_id": call_id}
                        for call_id, name, _, _ in validated_calls
                    ],
                },
            )
        conversation = _record_assistant_tool_turn(
            conversation,
            payload,
            validated_calls,
            state,
            rag_store,
            max_retries,
        )
        if progress_callback:
            progress_callback(
                "act",
                state.snapshot(),
            )

    if state.status == "running":
        state.status = "stopped"
        state.stop_reason = "Maximum autonomous decision rounds reached."
    if state.status == "completed" and not state.remaining_objectives:
        state.stop_reason = state.stop_reason or "Goal completed."
    elif state.status == "completed" and state.remaining_objectives:
        state.status = "stopped"
        state.stop_reason = (
            "Agent reported completion with remaining objectives."
        )

    if state.final_outcome:
        final_text = state.final_outcome
    else:
        final_text = _fallback_summary(state, state.stop_reason or "Stopped.")

    if state.status != "completed" and state.final_outcome:
        final_text = "{}\n\n{}".format(
            state.final_outcome,
            _fallback_summary(state, state.stop_reason or "Stopped."),
        )
    final_text = _save_completed_turn(
        store,
        session_id,
        conversation,
        state,
        final_text,
        max_messages,
    )
    return final_text, state


DEMO_GOALS = {
    "jobs": "Find jobs matching Python and AI skills.",
    "compare": "Compare the candidate profile against job JOB-001.",
    "rag": "Retrieve career information from local documents about Python skills.",
}


def _positive_integer(value):
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer")
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _load_rag_store(index_dir):
    try:
        import day6

        if not (Path(index_dir) / "metadata.json").is_file():
            return EmptyRagStore()
        return day6.FaissDocumentStore(
            index_dir=index_dir,
            embedder=day6.LocalSentenceEmbedder(),
        )
    except (ImportError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "Could not enable local RAG. Install Day 6 dependencies and "
            "check the local index: {}".format(error)
        ) from error


class EmptyRagStore:
    """Provide safe empty retrieval when Day 6 has no local index yet."""

    documents = []

    @staticmethod
    def search(question):
        return []


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run CareerPilot AI's bounded autonomous agent."
    )
    parser.add_argument("--session-id", help="Continue an existing Day 4 session.")
    parser.add_argument(
        "--memory-file",
        type=Path,
        default=DEFAULT_MEMORY_FILE,
        help="Day 4 local JSON conversation store.",
    )
    parser.add_argument(
        "--rag-index-dir",
        type=Path,
        default=Path(__file__).resolve().with_name(".careerpilot_rag"),
        help="Existing Day 6 local RAG index directory.",
    )
    parser.add_argument(
        "--with-rag",
        action="store_true",
        help="Enable retrieval from the local Day 6 RAG index.",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_integer,
        default=MAX_EXECUTION_STEPS,
        help="Maximum career/RAG tool executions per goal.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=MAX_RETRIES,
        help="Maximum retries for the same failed tool action.",
    )
    parser.add_argument(
        "--demo",
        nargs="?",
        const="all",
        choices=["all", "jobs", "compare", "rag"],
        help="Run one demonstration goal or all three.",
    )
    args = parser.parse_args(argv)
    if args.max_steps > MAX_EXECUTION_STEPS:
        parser.error("--max-steps cannot exceed {}".format(MAX_EXECUTION_STEPS))
    if not 0 <= args.max_retries <= MAX_RETRIES:
        parser.error("--max-retries must be between 0 and {}".format(MAX_RETRIES))

    store = day4.ConversationStore(args.memory_file)
    if store.load_warning:
        print("Memory warning: {}".format(store.load_warning), file=sys.stderr)
    try:
        if args.session_id is None:
            session_id = store.create_session()
        else:
            session_id = args.session_id
            store.get_messages(session_id)
    except (KeyError, ValueError, OSError) as error:
        print("Could not open conversation session: {}".format(error), file=sys.stderr)
        return 1

    needs_rag = args.with_rag or args.demo in {"all", "rag"}
    rag_store = None
    if needs_rag:
        try:
            rag_store = _load_rag_store(args.rag_index_dir)
        except RuntimeError as error:
            print(str(error), file=sys.stderr)
            return 1

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.", file=sys.stderr)
        return 1
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    if args.demo:
        demo_names = (
            ["jobs", "compare", "rag"]
            if args.demo == "all"
            else [args.demo]
        )
        for demo_name in demo_names:
            if demo_name == "rag" and rag_store is None:
                print("RAG demonstration requires --with-rag or --demo rag.")
                return 1
            if demo_name == "rag" and not getattr(rag_store, "documents", []):
                print("RAG demonstration has no indexed chunks; add documents with day6.py first.")
                continue
            goal = DEMO_GOALS[demo_name]
            print("\nGoal: {}".format(goal))
            final_text, state = run_autonomous_agent(
                goal,
                store,
                session_id,
                client=client,
                rag_store=rag_store,
                max_steps=args.max_steps,
                max_retries=args.max_retries,
                progress_callback=lambda stage, details: print(
                    "[{}] {}".format(stage, json.dumps(details, ensure_ascii=False))
                ),
            )
            print("Status: {}".format(state.status if state else "not started"))
            print(final_text)
        print("Session ID: {}".format(session_id))
        return 0

    if args.with_rag:
        print("Local RAG retrieval is enabled.")
    print("Session ID: {}".format(session_id))
    print("Type /exit to end this session.")
    while True:
        try:
            goal = input("\nCareer goal: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAgent session ended.")
            break
        if goal.casefold() in {"/exit", "exit", "quit"}:
            print("Agent session ended.")
            break
        if not goal:
            print("Enter a goal or /exit.")
            continue

        final_text, state = run_autonomous_agent(
            goal,
            store,
            session_id,
            client=client,
            rag_store=rag_store,
            max_steps=args.max_steps,
            max_retries=args.max_retries,
            progress_callback=lambda stage, details: print(
                "[{}] {}".format(stage, json.dumps(details, ensure_ascii=False))
            ),
        )
        print("\nStatus: {}".format(state.status if state else "not started"))
        print("Stop reason: {}".format(state.stop_reason if state else final_text))
        print(final_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
