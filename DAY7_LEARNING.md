# Day 7: Bounded Autonomous AI Agent

Day 7 builds a goal-driven agent that repeatedly observes its current state,
asks Groq to decide the next action, executes only an allowlisted tool, and
feeds the result back into the next decision. Execution has explicit step,
retry, tool-call, and decision-round limits.

## Autonomous agent versus fixed workflow

A fixed workflow follows a predetermined sequence. An autonomous agent
chooses the next action from the goal and its latest observations. CareerPilot
Day 7 can update its objectives, skip unneeded work, choose a different tool
after a result, or finish early. It is still bounded: the model cannot create
new Python functions, run shell commands, apply for jobs, or access external
accounts.

## Observe-decide-act loop

Each decision round works like this:

1. **Observe** the original goal, current plan, completed actions, previous
   observations, and retry counts.
2. **Decide** by sending that state and the available function schemas to
   Groq. The model may update the plan, request one or more existing tools, or
   report completion.
3. **Validate** tool names and JSON argument shapes against a fixed allowlist.
4. **Act** by dispatching Day 2/3 tools, or the optional Day 6 local retriever.
5. **Record** the tool result and associated `tool_call_id` in state and
   conversation history.
6. **Repeat** so the next model decision can adapt to those observations.
7. **Finish or stop** when the model reports completion, an error occurs, or a
   safety limit is reached.

## Dynamic planning and task state

`update_plan` lets the model set or revise a small list of remaining
objectives. The agent tracks the original goal, running/completed/stopped
status, execution history, completed actions, observations, retry counts,
remaining objectives, final outcome, and stop reason.

The plan is advisory, not executable code. Every actual action must use an
allowlisted tool and pass argument validation. Repeated retryable failures for
the same tool and arguments are capped. Changed arguments count as a different
action, but the overall execution-step and decision-round caps still apply.

## Tool orchestration

Day 7 combines Day 2's `get_all_jobs` and `count_jobs` with Day 3's search,
location, candidate-profile, and skill-match tools. If enabled, the Day 6
`FaissDocumentStore.search()` is exposed as local career-document retrieval.
RAG is optional, so normal Day 7 operation does not load the embedding model.

Two internal tools are also available:

- `update_plan` records the model's current objectives.
- `finish_goal` records the outcome and remaining objectives.

All model-issued calls are checked before dispatch. Unsupported names,
unexpected fields, malformed JSON, incorrect argument types, empty required
values, or unavailable RAG access are reported as failed actions. No arbitrary
Python or shell execution is supported.

## Error recovery and safety limits

- At most 12 career/RAG tool executions per goal.
- At most 2 retries after the initial attempt for an identical retryable
  action.
- At most 20 model decision rounds.
- At most 5 tool calls in one assistant response.
- Invalid tool names and malformed arguments are rejected, not run.
- A Day 4 session stores the user goal, assistant tool-call messages, matched
  tool results, final answer, and a structured Day 7 state summary.

The agent reports why it stopped, including completion, malformed output, API
failure, retry exhaustion, or reached limits.

## Architecture

```mermaid
flowchart TD
    U[User goal] --> M[Day 4 session history]
    M --> O[Observe goal and current state]
    O --> G[Groq chooses next action]
    G --> V[Validate against fixed allowlist]
    V --> D[Dispatch Day 2/3 tools or optional Day 6 RAG]
    D --> R[Record tool result and observation]
    R --> O
    G -->|finish_goal| F[Record outcome and remaining objectives]
    F --> P[Persist history and state through Day 4]
    P --> A[Print final summary and stop reason]
```

## Demonstration goals

The CLI includes three demonstrations:

1. Find jobs matching Python and AI skills.
2. Compare the candidate profile against `JOB-001`.
3. Retrieve career information from an existing local RAG index.

The jobs and candidate profile are fictional sample data. The RAG demo uses
documents indexed with Day 6; it does not invent a document result when the
local index is empty.

## Run and test

Set `GROQ_API_KEY` in `.env`, then run:

```powershell
python day7.py
python day7.py --demo jobs
python day7.py --demo compare
python day7.py --with-rag
python day7.py --demo rag
python day7.py --session-id YOUR_SESSION_ID
```

`--demo rag` requires Day 6 dependencies and previously indexed documents.
Use `--max-steps` and `--max-retries` to lower safety limits; the program
rejects values above its built-in caps.

Run the mock-based tests without a Groq API call:

```powershell
python -m pytest -q test_day7.py
```

## Limitations

- Model decisions can be mistaken; validation constrains execution but does
  not guarantee high-quality career advice.
- Completion is based on the model's `finish_goal` report, not a formal proof
  that every natural-language goal condition has been met.
- Tool data is fictional; Day 6 RAG can only retrieve from its local index.
- The agent is not authorized to apply for jobs, run commands, or act on
  external accounts.
- Session state is local transcript-style memory, not semantic memory.
