# Day 4: Memory and State Management

Day 4 adds local, session-based conversation memory to CareerPilot AI. It
reuses the Day 3 Groq model, tool schemas, and safe tool dispatcher. The
conversation store uses only Python's standard library and a local JSON file.

## What is state?

State is information an application keeps between actions. For a conversation
agent, state includes the messages exchanged so far and any tool calls and
results needed to understand the current discussion.

## Short-term and persistent memory

**Short-term memory** is the bounded message history sent to Groq for the
current response. It includes earlier user and assistant messages, plus
assistant tool calls and their matching tool results. The system prompt is
added separately to each request and is never saved as conversation history.

**Persistent memory** is the same conversation history saved locally so the
program can continue it after exiting. Day 4 stores sessions in
`careerpilot_memory.json`. This is ordinary JSON file storage, not a vector
database or an external service.

## What a session ID does

Each new conversation receives a UUID session ID. Use that ID when starting
Day 4 again to load the corresponding history. Each ID has its own message
list, so messages from separate conversations do not mix. Running `day4.py`
without `--session-id` starts a fresh session; `/new` starts another fresh
session from the interactive prompt.

## How JSON memory is loaded and saved

`ConversationStore` loads the JSON file when it is created. Missing files
start with an empty store. Invalid JSON or invalid records produce a warning
and are skipped rather than crashing the program.

The store saves only whitelisted conversation fields and redacts common
credential patterns in message text. It does not include the Groq API key,
client, or system prompt. Updates are written to a temporary file in the same
directory, flushed, and atomically replaced into the target file to reduce the
risk of partially written JSON.

The local memory file may still contain personal conversation text. Keep it
private; it is excluded from Git by `.gitignore`.

## How follow-up questions use memory

For each completed query, the agent:

1. Loads the selected session's completed message history.
2. Adds the new user message to a working copy.
3. Sends the system prompt separately, followed by bounded conversation
   history, to Groq.
4. Executes requested Day 3 tools and adds assistant tool-call messages and
   matching tool results by `tool_call_id`.
5. Continues tool rounds until Groq returns a final answer or the existing
   five-round limit is reached.
6. Saves the completed conversation turn to the selected session.

Errors or malformed responses do not persist an incomplete turn. Existing
saved history remains available for the next request.

## Context trimming

`trim_history` applies a configurable message-count limit to complete
conversation turns. It removes the oldest turns first and never saves or sends
an incomplete tool-call sequence. If the newest complete turn alone exceeds
the configured limit, that entire turn is retained rather than splitting its
tool calls from their results.

This is intentionally simple. A message-count limit does not measure token
usage, prioritize facts, summarize old messages, or decide which details are
semantically important. A single long turn may exceed the configured count.

## Architecture

```mermaid
flowchart TD
    U[User input and session ID] --> S[ConversationStore loads session]
    S --> C[Trim complete turns and append user message]
    C --> G[Groq request with separate system prompt and Day 3 tools]
    G -->|Tool calls| T[Day 3 allowlisted tool execution]
    T --> R[Append results by tool_call_id]
    R --> G
    G -->|Final answer| P[Trim complete turns and atomically save JSON]
    P --> O[Show answer and retain session ID]
```

## Practical example

Start a conversation:

```text
You: Find remote AI Engineer jobs.
CareerPilot AI: JOB-005 is a remote Generative AI Engineer sample listing.
```

Later, continue the same session with the displayed ID:

```powershell
python day4.py --session-id YOUR_SESSION_ID
```

Then ask:

```text
You: Which one matches my skills better?
```

The earlier question, answer, and any tool results are provided as context.
The model can use the prior listing information and request Day 3's skill
matching tools where appropriate. Job listings and candidate details remain
fictional sample data.

## Important functions

- `_normalize_session_id`: validates and canonicalizes UUID session IDs.
- `_normalize_message` and `_normalize_tool_call`: whitelist supported Groq
  message fields and redact common credential patterns.
- `_is_complete_turn` and `trim_history`: keep recent complete turns without
  breaking tool-call/result relationships.
- `ConversationStore`: loads sessions, creates IDs, retrieves history, and
  performs atomic JSON writes.
- `run_agent`: uses session history with Day 3's tools, maintains the Groq
  message format, and saves only completed interactions.
- `main`: starts a new session or resumes an existing one and handles `/new`
  and `/exit`.

## Run and test

Create a `.env` file with your own `GROQ_API_KEY`, then run:

```powershell
python day4.py
python day4.py --session-id YOUR_SESSION_ID
python day4.py --history-limit 30
```

Run the offline test suite:

```powershell
python -m unittest discover -v
```

Tests use temporary JSON files and mocked Groq responses; they do not make
live API calls.

## Limitations and future improvements

- This is bounded transcript memory, not long-term semantic or human-like
  memory. It cannot automatically retrieve facts from old, trimmed turns.
- The message-count limit is not a token limit and does not summarize old
  context.
- Conversation text is stored locally as readable JSON. Protect the file and
  avoid entering sensitive personal information.
- Credential redaction covers common patterns, but it cannot identify every
  possible secret format.
- Sessions have no expiration, encryption, or multi-user authentication.

Future work could add token-aware trimming, explicit user-controlled memory
summaries, session deletion, and stronger configurable privacy controls.
