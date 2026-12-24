# Day 2: Function Calling and Tool Execution

This project uses the existing Groq API configuration and model setting from
Day 1 (`GROQ_API_KEY` and `openai/gpt-oss-20b`). The job listings are **fictional
sample data** for learning and demonstration; they are not real vacancies.

## What function calling is

Function calling lets a language model request that an application run one of
its available functions. The model chooses a tool and supplies arguments; the
Python application, not the model, executes the function and returns its
result. The model can then explain that result to the user.

## What tool schemas are

A tool schema describes a callable function to the model. Each schema in
`day2.py` names the function, explains when to use it, defines its JSON input
parameters, and lists required parameters. `additionalProperties: false` keeps
the requested inputs constrained to the declared schema.

## How tool execution works

`execute_tool` checks the requested name against a fixed allowlist, parses the
JSON arguments, checks that their shape and types match that tool, and calls
only the matching Python function. Unknown names, malformed JSON, extra keys,
and invalid argument types return an error object. The code never evaluates
Python supplied by the model or dynamically executes arbitrary functions.

## What an agent loop is

An agent loop repeatedly sends the conversation and tool schemas to Groq with
automatic tool selection (`tool_choice="auto"`). If Groq requests tools, the
application runs them and sends their results back as tool messages. Groq then
continues, either requesting another round or returning a natural-language
answer. The loop allows at most five tool-call rounds.

## Architecture

```mermaid
flowchart TD
    U[User query] --> A[run_agent]
    A --> G[Groq chat completion with schemas]
    G -->|Final answer| U
    G -->|Tool call| V[execute_tool validation and allowlist]
    V --> F[search_jobs / get_all_jobs / count_jobs]
    F --> R[Tool result]
    R --> A
```

## Important functions and data

- `JOBS`: five fictional listings, each with a job ID, title, company,
  location, and required skills.
- `search_jobs(skill, role)`: case-insensitive search; supplied skill and role
  filters must both match. An empty string skips that filter.
- `get_all_jobs()`: returns copies of all listings.
- `count_jobs()`: returns the number of listings.
- `TOOLS`: JSON schemas exposed to Groq for automatic tool selection.
- `execute_tool(tool_name, raw_arguments)`: validates and dispatches a tool
  request through the fixed allowlist.
- `run_agent(user_input, max_tool_rounds=5)`: runs the Groq request/tool/result
  loop and returns the final answer plus the names of requested tools.
- `main()`: runs one interactive query, or the sample queries with `--demo`.

## Setup and run

Use the project virtual environment and install dependencies if needed:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set `GROQ_API_KEY` in the existing `.env` file in the project root. Keep that
file private; do not commit it. The model is set by `MODEL` in `day2.py`.

Run one interactive query:

```powershell
python day2.py
```

Run all four sample queries:

```powershell
python day2.py --demo
```

Each query prints the tool names requested by the model and the final response.
The demonstration needs a valid Groq API key and network access.

Run the local tests (no API key or network request required):

```powershell
python -m unittest test_day2.py
```

## Example test cases and expected behavior

| User query | Expected tool behavior |
| --- | --- |
| Find AI Engineer jobs requiring Python. | `search_jobs` returns fictional listings whose titles contain “AI Engineer,” including Generative AI Engineer. |
| Show all available jobs. | `get_all_jobs` returns all five fictional listings. |
| How many jobs are available? | `count_jobs` returns `5`. |
| Find Machine Learning Engineer jobs requiring Python. | `search_jobs` returns the fictional Machine Learning Engineer listing. |

The exact wording of the model's natural-language response can vary, but it
should be based on the returned sample data and should not invent listings.
