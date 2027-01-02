# CareerPilot AI

CareerPilot AI is a beginner-friendly career assistant project built with
Python and Groq. It demonstrates job-description analysis, LLM tool calling
over fictional sample data, and session-based conversation memory.

> **Scope note:** This project does not search real job boards, match uploaded
> resumes, or submit job applications. Day 2 and Day 3 job listings and the
> candidate profile are fictional sample data.

## Problem statement

Job seekers often need help understanding what a role asks for, which skills
they already have, and how to explore job-search automation concepts. This
project provides a starting point for those tasks while demonstrating how to
connect a Python application to an LLM and how to safely expose limited Python
tools to it.

## Current features

### Day 1: Groq LLM integration

`main.py` asks the user to paste a job description, compares it with a
hard-coded sample candidate profile, and asks the LLM to provide:

- A job-role summary and required technical skills
- Matching and missing skills
- Candidate strengths and areas for improvement
- A suitability score and recommendation
- Five interview questions

The program uses the OpenAI-compatible Python client configured for Groq's
API. It analyzes the supplied text; it does not fetch job descriptions from
external job boards.

### Day 2: Function calling and tool execution

`day2.py` exposes three Python tools over five fictional sample job listings:

- `search_jobs(skill, role)` finds jobs matching the given skill and role
  filters (either filter can be an empty string).
- `get_all_jobs()` returns all sample listings.
- `count_jobs()` returns the number of sample listings.

Groq chooses tools automatically from their JSON schemas. The application
validates tool names and arguments against a fixed allowlist, executes only
the known functions, and returns their results to the model. The agent loop
allows up to five tool-call rounds.

### Day 3: Multiple tools and decision making

`day3.py` reuses the Day 2 job data and exposes tools for job search, location
filtering, candidate-profile lookup, and skill-match calculation. Groq can
request several tools in one response or request more tools after inspecting
earlier results.

### Day 4: Memory and state management

`day4.py` adds separate UUID-based conversation sessions. It keeps bounded
message history—including tool-call and result relationships—and stores
completed turns in a local JSON file. Start a new session or resume one using
its session ID. The JSON memory file stays local and is excluded from Git.
This is bounded conversation history, not semantic or human-like long-term
memory.

### Day 8: Multi-agent systems

`day8.py` uses a Groq-powered Coordinator Agent to select from four bounded
specialists: Job Search, Resume Analysis, Skill Gap, and Research. The
specialists reuse the validated Day 2/3 tools, Day 3 sample candidate profile,
and optional Day 6 local RAG index. Shared state records their tasks, statuses,
inputs, outputs, errors, and the final report. Tool execution, specialist
retries, and coordinator rounds are capped. The offline `--demo` uses fictional
sample data and does not require an API key.

## Technology stack

- Python
- Groq API
- Groq Python SDK (`groq`)
- OpenAI-compatible Python SDK (`openai`) for Day 1
- `python-dotenv` for loading `GROQ_API_KEY` from `.env`
- Python standard library JSON and UUID modules for Day 4 session memory
- Python `unittest` for offline tests

The model identifier configured in the Groq-powered scripts is
`openai/gpt-oss-20b`. Model availability depends on the Groq account and API.

## Project structure

```text
CareerPilot-AI/
├── .gitignore          # Excludes local environment and Python cache
├── DAY2_LEARNING.md    # Day 2 concepts, architecture, and examples
├── DAY3_LEARNING.md    # Day 3 multi-tool concepts and examples
├── DAY4_LEARNING.md    # Day 4 memory concepts and examples
├── DAY5_LEARNING.md    # Day 5 plan-execute-reflect workflow
├── DAY6_LEARNING.md    # Day 6 local retrieval-augmented generation
├── DAY7_LEARNING.md    # Day 7 bounded autonomous agent
├── DAY8_LEARNING.md    # Day 8 multi-agent coordination
├── day2.py             # Sample job data, tools, schemas, and agent loop
├── day3.py             # Multiple career tools and tool orchestration
├── day4.py             # Session memory, JSON storage, and interactive CLI
├── day5.py             # Plan-execute-reflect workflow
├── day6.py             # Local FAISS document retrieval and RAG
├── day7.py             # Bounded autonomous career agent
├── day8.py             # Coordinator and specialized career agents
├── main.py             # Day 1 job-description analysis
├── requirements.txt    # Python dependencies
├── test_day2.py        # Offline Day 2 tool tests
├── test_day3.py        # Offline Day 3 tool and orchestration tests
├── test_day4.py        # Offline Day 4 memory and agent tests
├── test_day5.py        # Day 5 workflow tests
├── test_day6.py        # Day 6 local RAG tests
├── test_day7.py        # Day 7 autonomous agent tests
└── test_day8.py        # Mocked Day 8 multi-agent tests
```

Create a local `.env` file for your API key. The local `careerpilot_memory.json`
file stores conversation sessions and is ignored by Git.

## Architecture and agent workflow

Day 1 sends a candidate profile and the user's job description to Groq and
prints the generated analysis. Day 2 uses a tool-calling loop:

```mermaid
flowchart TD
    U[User query] --> A[Day 2 agent loop]
    A --> G[Groq chat completion with tool schemas]
    G -->|Tool request| V[Validate name and arguments]
    V --> T[Run allowlisted Python tool]
    T --> R[Return tool result]
    R --> A
    G -->|Final natural-language answer| U
```

The model requests a tool; the Python application performs the execution. The
model cannot execute arbitrary Python through this tool interface.

## Installation

1. Install Python and create or activate a virtual environment. For example,
   in Windows PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root and add your own Groq API key:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key_here
   ```

   Replace the placeholder locally; never commit a real key or paste it into
   source code. The `.env` file is listed in `.gitignore`.

## Run the project

Run Day 1's job-description analysis:

```bash
python main.py
```

Paste a job description when prompted. The program sends the candidate profile
and description to the Groq API.

Run Day 2 with an interactive query:

```bash
python day2.py
```

Run the four sample queries:

```bash
python day2.py --demo
```

Run Day 3's multi-tool agent:

```bash
python day3.py
python day3.py --demo
```

Run Day 4's memory-enabled interactive agent:

```bash
python day4.py
```

Continue a conversation by passing its displayed session ID:

```bash
python day4.py --session-id YOUR_SESSION_ID
```

Use `/new` inside the CLI to start another fresh session, or `/exit` to quit.
The prior-history target defaults to 40 messages and can be changed, for
example, with `python day4.py --history-limit 30`. Complete turns remain intact,
so a single oversized turn can exceed that target. All live model interactions
require a valid `GROQ_API_KEY` and network access.

Run Day 8 interactively with a Groq API key:

```bash
python day8.py
```

Run the offline multi-agent demonstration without an API key:

```bash
python day8.py --demo
```

Enable the optional local Day 6 index for interactive research:

```bash
python day8.py --with-rag
```

## Run tests

Run all offline tests with:

```bash
python -m unittest discover -v
```

Day 2–4 tests use local sample data and mocked Groq responses; they do not
make API calls or require an API key. Day 4 storage tests use temporary
directories. To run the suite with pytest instead, use `python -m pytest -q`
if pytest is installed.

Run Day 8 tests specifically with:

```bash
python -m pytest -v test_day8.py
```

Day 8 tests mock Groq responses and use fake local RAG stores; they do not
make API calls or require an API key.

## Current limitations

- The five Day 2 job listings are fictional sample data, not real vacancies.
- There is no integration with job boards or live job-search service.
- Day 4 stores bounded conversation transcripts in a local, readable JSON file.
  It does not provide semantic retrieval, encryption, session expiration, or
  multi-user authentication.
- Day 1 uses a candidate profile hard-coded in `main.py`; it does not parse a
  resume file or provide a resume-upload workflow.
- Day 1 analyzes the job description entered by the user; it does not retrieve
  or verify role details independently.
- No application submission, account management, or autonomous job
  application feature is implemented.
- Responses depend on the configured model and can vary. Review generated
  analysis rather than treating it as definitive career advice.

## Future development roadmap

These are possible future directions, not implemented features:

1. Move the candidate profile into safe, editable configuration.
2. Add optional resume parsing with clear user consent and privacy handling.
3. Replace fictional listings with a documented, permitted job-data source.
4. Add token-aware context management and user-controlled memory summaries.
5. Improve configuration, logging, and input validation as the project grows.
6. Consider application workflow support only with explicit user review and
   approval at each consequential step.

## Security and privacy

Keep `.env` private and never commit API keys. User-provided job descriptions
and queries are sent to the configured Groq API for model processing; avoid
including sensitive personal information unless you have considered the
provider's data handling terms.
