# Day 3: Multiple Tools and Decision Making

Day 3 extends CareerPilot AI with several tools that the Groq model can select
based on a user's career question. It reuses the fictional job listings and
job-search implementation from `day2.py`; Day 1 and Day 2 files remain
unchanged.

## What is a multi-tool agent?

A multi-tool agent is an application that gives a language model a set of
specific tools and lets it request the tools useful for a task. The model
decides which tools to call, what arguments to provide, and whether to ask for
more information after seeing earlier results. Python validates and executes
only the functions explicitly made available.

## Tools available in Day 3

- `search_jobs(skill="", role="")`: searches the Day 2 fictional jobs by
  required skill and/or title.
- `filter_jobs_by_location(location="")`: filters those listings by location;
  `Remote` works as a case-insensitive partial match.
- `get_candidate_profile()`: returns a copy of the sample education, skills,
  projects, and career goal.
- `calculate_skill_match(job_id)`: compares a listing's required skills with
  the sample candidate's skills and returns matching skills, missing skills,
  and the percentage of required skills that match. Unknown IDs return an
  error result; a job with no required skills would have a 0 percent match
  rather than causing division by zero.

All job listings and candidate information in this learning project are
fictional/sample data.

## How tool selection and multiple calls work

`TOOLS` contains a schema for each function: its name, description, accepted
JSON parameters, required inputs, and whether extra fields are allowed. Each
Groq request sends these schemas with `tool_choice="auto"`. The model can
request several tools in one assistant response, or request additional tools
after receiving results from an earlier round.

The application checks each tool name against an explicit allowlist, parses
its JSON arguments, rejects unknown or unexpected fields, checks input types,
and calls only the corresponding Python function. It does not execute
model-generated Python code.

## Sequential versus parallel execution

Tool calls in a single response are executed sequentially in the order
requested by the model. These tools only read a small local in-memory sample
database, so parallel execution would add concurrency and ordering complexity
without a meaningful speed benefit. Sequential processing also makes it easy
to pair every tool result with its `tool_call_id`. Across rounds, the model
receives the earlier results and can decide which dependent call to make next.

## Tool results and the agent loop

For each model response, `run_agent` appends the assistant message to the
conversation. For every requested call it then appends a tool message with the
matching `tool_call_id`, tool name, and JSON-encoded result. Groq sees the full
conversation on the next request and either asks for more tools or returns a
final natural-language answer. The loop allows at most five tool-call rounds.

## Architecture

```mermaid
flowchart TD
    U[User career query] --> A[run_agent]
    A --> G[Groq model with four tool schemas]
    G -->|One or more tool calls| V[Validate names and JSON arguments]
    V --> T[Execute allowlisted tools sequentially]
    T --> R[Append result by tool_call_id]
    R --> A
    G -->|Final response| U
```

## Important functions and code flow

- `search_jobs`, `filter_jobs_by_location`, `get_candidate_profile`, and
  `calculate_skill_match` implement the four independently usable tools.
- `TOOLS` describes the functions to Groq.
- `TOOL_FUNCTIONS`, `TOOL_ARGUMENTS`, and `REQUIRED_ARGUMENTS` define the
  dispatch allowlist and argument validation rules.
- `execute_tool(tool_name, raw_arguments)` validates a single call and returns
  its result or an error object.
- `_read_tool_calls(response)` validates the basic shape of a Groq response.
- `run_agent(user_input, max_tool_rounds=5)` manages conversation history,
  multiple calls in each round, sequential follow-up rounds, API errors, and
  the maximum-round limit.
- `main()` runs one interactive query or the four prompts in `--demo` mode.

## Example

For the query:

> Find remote AI Engineer jobs and tell me how well my skills match each job.

The model can request a role search and a location filter, inspect those
results, then request the candidate profile and skill comparisons for relevant
job IDs. The exact call order is chosen by the model, not hard-coded as a
workflow. The application returns each result to Groq with its own call ID so
the model can compose a readable answer. For these sample listings, the only
remote result whose title contains “AI Engineer” is Generative AI Engineer
(`JOB-005`); its required skills can then be compared against the sample
candidate profile.

Other demo prompts include:

- Find Python jobs and compare my skills.
- Show my candidate profile.
- Find jobs that require Python.

## Run and test

Set `GROQ_API_KEY` in the project `.env` file, then run:

```powershell
python day3.py
python day3.py --demo
```

The demo makes live Groq requests. Offline tests do not need a real API key:

```powershell
python -m pytest -q
```

The Day 3 tests mock Groq responses to exercise tool dispatch and orchestration
without making API calls.

## Limitations and possible improvements

- Job listings and candidate details are fictional and stored in Python code.
- Skill matching uses case-insensitive exact skill-name matching; it does not
  understand synonyms, experience depth, or skill levels.
- This implementation does not query live job boards, parse uploaded resumes,
  submit applications, or provide persistent conversation history.
- The model can choose tools imperfectly; tool output is validated, but the
  final explanation should still be reviewed.

Possible next improvements include configurable candidate data, synonym-aware
skill matching, a permitted live job-data source, and additional tests for
network failures and malformed model output.
