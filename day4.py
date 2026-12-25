import argparse
import copy
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

import day3

load_dotenv()

MODEL = day3.MODEL
MAX_TOOL_ROUNDS = day3.MAX_TOOL_ROUNDS
DEFAULT_HISTORY_LIMIT = 40
DEFAULT_MEMORY_FILE = Path(__file__).resolve().with_name(
    "careerpilot_memory.json"
)
SYSTEM_PROMPT = day3.SYSTEM_PROMPT

_SECRET_PATTERNS = [
    re.compile(r"\b(?:gsk[_-]|sk[-_])[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(
        r"(?i)\b[A-Z0-9_]*(?:api[ _-]?key|password|secret|access[ _-]?token)"
        r"\s*[:=]\s*[^\s,;]+"
    ),
]


def _redact_text(value):
    """Redact common credential formats before they enter conversation memory."""
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    return value


def _normalize_session_id(session_id):
    if not isinstance(session_id, str):
        raise ValueError("Session ID must be a UUID string.")
    try:
        parsed_id = uuid.UUID(session_id)
    except (ValueError, AttributeError, TypeError):
        raise ValueError("Session ID must be a valid UUID string.")
    normalized_id = str(parsed_id)
    if session_id.lower() != normalized_id:
        raise ValueError("Session ID must use the standard UUID format.")
    return normalized_id


def _normalize_tool_call(tool_call):
    if not isinstance(tool_call, dict):
        raise ValueError("Assistant tool calls must be objects.")

    call_id = tool_call.get("id")
    function = tool_call.get("function")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("Assistant tool calls must have an ID.")
    if tool_call.get("type", "function") != "function":
        raise ValueError("Only function tool calls can be stored.")
    if not isinstance(function, dict):
        raise ValueError("Assistant tool calls must include a function.")

    name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, str):
        raise ValueError("Tool calls must include a function name and arguments.")

    return {
        "id": _redact_text(call_id),
        "type": "function",
        "function": {
            "name": _redact_text(name),
            "arguments": _redact_text(arguments),
        },
    }


def _normalize_message(message):
    """Whitelist Groq message fields and redact credential-like text."""
    if not isinstance(message, dict):
        raise ValueError("Conversation messages must be objects.")

    role = message.get("role")
    if not isinstance(role, str) or role not in {"user", "assistant", "tool"}:
        raise ValueError("Conversation message has an invalid role.")

    content = message.get("content")
    if role == "assistant" and content is None:
        normalized = {"role": role, "content": None}
    elif isinstance(content, str):
        normalized = {"role": role, "content": _redact_text(content)}
    else:
        raise ValueError("Conversation message content must be text.")

    if role == "assistant":
        raw_tool_calls = message.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise ValueError("Assistant tool_calls must be a list.")
        if raw_tool_calls:
            normalized_tool_calls = [
                _normalize_tool_call(tool_call)
                for tool_call in raw_tool_calls
            ]
            call_ids = [tool_call["id"] for tool_call in normalized_tool_calls]
            if len(set(call_ids)) != len(call_ids):
                raise ValueError("Assistant tool call IDs must be unique.")
            normalized["tool_calls"] = normalized_tool_calls
    elif role == "tool":
        call_id = message.get("tool_call_id")
        name = message.get("name")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Tool results must include a tool_call_id.")
        if not isinstance(name, str):
            raise ValueError("Tool results must include a tool name.")
        normalized["tool_call_id"] = _redact_text(call_id)
        normalized["name"] = _redact_text(name)

    return normalized


def _is_complete_turn(messages):
    """Check that a user turn ends with a final answer and has paired tools."""
    if not messages or messages[0].get("role") != "user":
        return False

    index = 1
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            return False

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return index == len(messages) - 1

        expected_ids = [call["id"] for call in tool_calls]
        if len(set(expected_ids)) != len(expected_ids):
            return False

        index += 1
        returned_ids = set()
        for _ in expected_ids:
            if index >= len(messages):
                return False
            tool_result = messages[index]
            if tool_result.get("role") != "tool":
                return False
            call_id = tool_result.get("tool_call_id")
            if call_id not in expected_ids or call_id in returned_ids:
                return False
            returned_ids.add(call_id)
            index += 1

        if returned_ids != set(expected_ids):
            return False

    return False


def trim_history(messages, max_messages=DEFAULT_HISTORY_LIMIT):
    """Keep the newest complete user turns without splitting tool exchanges."""
    if (
        not isinstance(max_messages, int)
        or isinstance(max_messages, bool)
        or max_messages < 1
    ):
        raise ValueError("max_messages must be a positive integer.")
    if not isinstance(messages, list):
        raise ValueError("Conversation history must be a list.")

    normalized_messages = []
    for message in messages:
        try:
            normalized_messages.append(_normalize_message(message))
        except ValueError:
            continue

    turns = []
    current_turn = []
    for message in normalized_messages:
        if message["role"] == "user":
            if current_turn and _is_complete_turn(current_turn):
                turns.append(current_turn)
            current_turn = [message]
        elif current_turn:
            current_turn.append(message)

    if current_turn and _is_complete_turn(current_turn):
        turns.append(current_turn)

    selected_turns = []
    selected_count = 0
    for turn in reversed(turns):
        if selected_turns and selected_count + len(turn) > max_messages:
            break
        selected_turns.append(turn)
        selected_count += len(turn)

    selected_turns.reverse()
    return [message for turn in selected_turns for message in turn]


class ConversationStore:
    """Load and safely persist separate conversation histories in JSON."""

    def __init__(self, path=DEFAULT_MEMORY_FILE):
        self.path = Path(path)
        self.sessions = {}
        self.load_warning = None
        self._load()

    def _load(self):
        try:
            with self.path.open("r", encoding="utf-8") as memory_file:
                data = json.load(memory_file)
        except FileNotFoundError:
            return
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            self.load_warning = "Could not load memory file: {}".format(error)
            return

        if (
            not isinstance(data, dict)
            or data.get("version") != 1
            or not isinstance(data.get("sessions"), dict)
        ):
            self.load_warning = "Memory file has an unsupported or invalid format."
            return

        for stored_id, record in data["sessions"].items():
            try:
                session_id = _normalize_session_id(stored_id)
                raw_messages = record["messages"]
                if not isinstance(raw_messages, list):
                    raise ValueError("Session messages must be a list.")
                messages = [_normalize_message(item) for item in raw_messages]
            except (KeyError, ValueError, TypeError):
                self.load_warning = (
                    "Some invalid session data was skipped while loading memory."
                )
                continue

            complete_messages = trim_history(
                messages,
                max_messages=max(1, len(messages)),
            )
            if len(complete_messages) != len(messages):
                self.load_warning = (
                    "Incomplete conversation turns were skipped while loading memory."
                )
            self.sessions[session_id] = complete_messages

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "sessions": {
                session_id: {"messages": messages}
                for session_id, messages in self.sessions.items()
            },
        }
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=self.path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def create_session(self):
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = []
        try:
            self._write()
        except OSError:
            del self.sessions[session_id]
            raise
        return session_id

    def get_messages(self, session_id):
        normalized_id = _normalize_session_id(session_id)
        if normalized_id not in self.sessions:
            raise KeyError("No conversation found for session ID.")
        return copy.deepcopy(self.sessions[normalized_id])

    def save_messages(
        self,
        session_id,
        messages,
        max_messages=DEFAULT_HISTORY_LIMIT,
    ):
        normalized_id = _normalize_session_id(session_id)
        if normalized_id not in self.sessions:
            raise KeyError("No conversation found for session ID.")

        normalized_messages = [_normalize_message(item) for item in messages]
        complete_messages = trim_history(normalized_messages, max_messages)
        previous_messages = self.sessions[normalized_id]
        self.sessions[normalized_id] = complete_messages
        try:
            self._write()
        except OSError:
            self.sessions[normalized_id] = previous_messages
            raise


def _extract_assistant_message(response):
    try:
        choices = response.choices
        if not choices:
            return None
        assistant_message = choices[0].message
        payload = assistant_message.model_dump(exclude_none=True)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None

    try:
        normalized = _normalize_message(payload)
    except ValueError:
        return None
    if normalized["role"] != "assistant":
        return None
    return assistant_message, normalized


def run_agent(
    store,
    session_id,
    user_input,
    max_messages=DEFAULT_HISTORY_LIMIT,
    max_tool_rounds=MAX_TOOL_ROUNDS,
):
    """Answer one query using a session's bounded history and Day 3 tools."""
    if not isinstance(user_input, str) or not user_input.strip():
        return "Please enter a non-empty career query.", []
    if (
        not isinstance(max_messages, int)
        or isinstance(max_messages, bool)
        or max_messages < 1
    ):
        return "The history limit must be a positive integer.", []
    if (
        not isinstance(max_tool_rounds, int)
        or isinstance(max_tool_rounds, bool)
        or max_tool_rounds < 0
        or max_tool_rounds > MAX_TOOL_ROUNDS
    ):
        return (
            "The tool-round limit must be between 0 and {}.".format(
                MAX_TOOL_ROUNDS
            ),
            [],
        )

    try:
        prior_messages = store.get_messages(session_id)
    except (KeyError, ValueError) as error:
        return "Invalid session: {}".format(error), []

    if not os.getenv("GROQ_API_KEY"):
        return "GROQ_API_KEY is missing. Add it to your .env file.", []

    conversation = trim_history(prior_messages, max_messages)
    conversation.append(
        {"role": "user", "content": _redact_text(user_input.strip())}
    )
    requested_tools = []
    completed_tool_rounds = 0

    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    except APIError as error:
        return "Groq API error: {}".format(error), requested_tools

    while True:
        request_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *conversation,
        ]
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=request_messages,
                tools=day3.TOOLS,
                tool_choice="auto",
            )
        except APIError as error:
            return "Groq API error: {}".format(error), requested_tools

        extracted = _extract_assistant_message(response)
        if extracted is None:
            return "Groq returned a malformed response.", requested_tools

        _, assistant_payload = extracted
        tool_calls = assistant_payload.get("tool_calls", [])
        if not tool_calls:
            answer = assistant_payload.get("content")
            if not isinstance(answer, str) or not answer:
                return "Groq returned an empty or invalid final response.", requested_tools
            conversation.append(assistant_payload)
            try:
                store.save_messages(
                    session_id,
                    conversation,
                    max_messages=max_messages,
                )
            except (OSError, ValueError, KeyError) as error:
                return (
                    "Answer generated, but the conversation could not be saved: "
                    "{}".format(error),
                    requested_tools,
                )
            return answer, requested_tools

        if completed_tool_rounds >= max_tool_rounds:
            return (
                "Maximum of {} tool-call rounds reached.".format(
                    max_tool_rounds
                ),
                requested_tools,
            )

        conversation.append(assistant_payload)
        for tool_call in tool_calls:
            tool_name = tool_call["function"]["name"]
            requested_tools.append(tool_name)
            result = day3.execute_tool(
                tool_name,
                tool_call["function"]["arguments"],
            )
            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "name": tool_name,
                    "content": json.dumps(result),
                }
            )
        completed_tool_rounds += 1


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
        description="Run CareerPilot AI with persistent conversation memory."
    )
    parser.add_argument(
        "--session-id",
        help="Continue an existing conversation by its session ID.",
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
        help="Target number of prior history messages to retain.",
    )
    args = parser.parse_args(argv)

    store = ConversationStore(args.memory_file)
    if store.load_warning:
        print("Memory warning: {}".format(store.load_warning), file=sys.stderr)

    try:
        if args.session_id is not None:
            session_id = _normalize_session_id(args.session_id)
            store.get_messages(session_id)
        else:
            session_id = store.create_session()
    except (ValueError, KeyError, OSError) as error:
        print("Could not start conversation: {}".format(error), file=sys.stderr)
        return 1

    print("Session ID: {}".format(session_id))
    print("Type /new to start a fresh session or /exit to quit.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nConversation ended.")
            break

        if user_input.casefold() in {"/exit", "exit", "quit"}:
            print("Conversation ended.")
            break
        if user_input.casefold() == "/new":
            try:
                session_id = store.create_session()
            except OSError as error:
                print("Could not start a new session: {}".format(error))
                continue
            print("\nNew session ID: {}".format(session_id))
            continue
        if not user_input:
            print("Please enter a message, /new, or /exit.")
            continue

        answer, requested_tools = run_agent(
            store,
            session_id,
            user_input,
            max_messages=args.history_limit,
        )
        if requested_tools:
            print("Tools used: {}".format(", ".join(requested_tools)))
        print("CareerPilot AI: {}".format(answer))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
