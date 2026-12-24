# CareerPilot AI

CareerPilot AI is a small, beginner-friendly career assistant project built
with Python and Groq. It currently demonstrates two capabilities: analyzing a
user-provided job description against a sample candidate profile, and using
LLM function calling to query a small fictional job database.

> **Scope note:** This project does not search real job boards, match uploaded
> resumes, or submit job applications. Day 2's job listings are fictional
> sample data.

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

## Technology stack

- Python
- Groq API
- Groq Python SDK (`groq`)
- OpenAI-compatible Python SDK (`openai`) for Day 1
- `python-dotenv` for loading `GROQ_API_KEY` from `.env`
- Python `unittest` for Day 2's local tests

The model identifier currently configured in both programs is
`openai/gpt-oss-20b`. Model availability depends on the Groq account and API.

## Project structure

```text
CareerPilot-AI/
├── .gitignore          # Excludes local environment and Python cache
├── DAY2_LEARNING.md    # Day 2 concepts, architecture, and examples
├── day2.py             # Sample job data, tools, schemas, and agent loop
├── main.py             # Day 1 job-description analysis
├── requirements.txt    # Python dependencies
└── test_day2.py        # Offline tests for Day 2 job tools
```

Create a local `.env` file for your API key. It is intentionally not part of
the project files to commit.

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

The Day 2 output includes the tool name requested by the model and its final
response. Both Day 1 and Day 2 require a valid `GROQ_API_KEY` and network access.

## Run tests

The Day 2 tests exercise the local job tools and argument validation. They do
not make Groq API requests and do not require a key:

```bash
python -m unittest test_day2.py
```

## Current limitations

- The five Day 2 job listings are fictional sample data, not real vacancies.
- There is no integration with job boards or live job-search service.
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
4. Add focused tests for API error handling and multi-round tool calls.
5. Improve configuration, logging, and input validation as the project grows.
6. Consider application workflow support only with explicit user review and
   approval at each consequential step.

## Security and privacy

Keep `.env` private and never commit API keys. User-provided job descriptions
and queries are sent to the configured Groq API for model processing; avoid
including sensitive personal information unless you have considered the
provider's data handling terms.
