# Day 8: Multi-Agent Systems

Day 8 turns CareerPilot AI into a small team of specialist agents coordinated
by one central agent. The Coordinator Agent plans and combines work; each
specialist has a narrow responsibility and only uses approved local tools.
The agents share structured task inputs and results, not unrestricted
conversation or executable code.

All job listings and the Day 3 candidate profile are fictional learning data.
Research uses only documents already indexed in the optional local Day 6 RAG
store. This project does not connect to real job boards or submit applications.

## Single-agent and multi-agent designs

A single agent must interpret a goal, decide which tools to use, analyze the
candidate, find skill gaps, and research career information. A multi-agent
design separates those responsibilities:

- The **Coordinator Agent** selects specialists, gives each a task, tracks
  their statuses, and combines their structured results.
- The **Job Search Agent** uses a bounded set of Day 2/3 tools to search and
  filter fictional job listings.
- The **Resume Analysis Agent** reads the existing Day 3 sample candidate
  profile and compares its actual skills to discovered job requirements. It
  does not add employment history or qualifications that are not in the
  profile.
- The **Skill Gap Agent** calls Day 3's skill-match function for the discovered
  job IDs, then turns the returned missing skills into a generic practical
  learning roadmap.
- The **Research Agent** retrieves chunks from a local Day 6 index. It returns
  source filenames and explicitly reports when the index is unavailable or
  has no relevant results.

## How agents communicate

Each agent returns an `AgentResult` with a status, a structured output, an
optional error, and a retryable flag. `SharedState` stores the original goal,
the selected agents, each agent's task, limited input, output, status, errors,
attempt count, and the final report.

Inputs are deliberately scoped. Job search receives the goal and its assigned
search task. Resume analysis and skill-gap analysis receive discovered jobs
and their assigned task. Research receives only its question. Results pass
between specialists only where needed: job-search results become the job
inputs for resume and skill-gap analysis.

## Architecture and execution flow

```mermaid
flowchart TD
    U[User career goal] --> C[Coordinator selects specialists]
    C --> V[Validate agent names and bounded tasks]
    V --> J[Job Search Agent]
    J -->|fictional jobs| R[Resume Analysis Agent]
    J -->|job IDs and requirements| S[Skill Gap Agent]
    U --> Q[Research Agent task]
    Q --> L[Optional local Day 6 RAG]
    R --> X[Structured shared state]
    S --> X
    L --> X
    X --> F[Coordinator generates combined report]
    F --> O[Final report and statuses]
```

The Coordinator requests one structured `delegate_to_agents` function call.
The application checks the returned agent names, task fields, duplicate
agents, and agent count before calling any specialist. Specialists do not get
their own arbitrary tool registry: the Job Search Agent can use only its
Day 2/3 job tools, while the other specialists call fixed Python functions or
the local retriever.

## Important implementation pieces

- `run_multi_agent()` validates the goal and retry configuration, requests a
  delegation plan, builds shared state, runs selected specialists, and returns
  the final report with the state object.
- `CoordinatorAgent.select_agents()` calls Groq with the fixed delegation
  schema. `CoordinatorAgent.generate_report()` combines only the structured
  specialist results.
- `_validate_delegations()` rejects malformed plans, unknown or duplicate
  specialists, unexpected fields, and oversized task descriptions.
- `JobSearchAgent.run()` makes bounded Groq tool-calling rounds and executes
  only `search_jobs`, `get_all_jobs`, or `filter_jobs_by_location` through the
  existing Day 2/3 dispatchers.
- `ResumeAnalysisAgent.run()` uses `day3.get_candidate_profile()` and
  `day3.calculate_skill_match()` to report explicit profile facts and
  comparisons.
- `SkillGapAgent.run()` uses the same skill-match tool results and creates
  roadmap steps only for the returned missing skills.
- `ResearchAgent.run()` searches an injected Day 6 local store when present.
  An absent index is a structured “unavailable” result, not a crash.
- `SharedState.as_dict()` produces a serializable snapshot of the goal,
  specialist executions, errors, statuses, and report.

The live system uses `day3.MODEL` and the existing `GROQ_API_KEY` environment
variable. No new package or paid service is required.

## Safety and execution limits

- At most four selected specialists, each from a fixed allowlist.
- At most eight specialist executions total, including the bounded retry.
- At most one retry per failed specialist; only retryable failures are retried.
- At most three coordinator rounds. Normal operation uses one planning round
  and one report-generation round.
- At most three tool calls per Job Search response and three tool rounds.
- Goal and task text lengths are bounded.
- Invalid tool names, malformed arguments, and unexpected tools are rejected.
- No arbitrary Python, shell commands, external account actions, or job
  applications are exposed.
- If an agent fails, other selected agents still run. The report includes the
  failure; a deterministic structured fallback is used if final report
  generation fails.

## Run the system

Install the project's existing dependencies and set `GROQ_API_KEY` in the
local `.env` file to use the interactive coordinator:

```powershell
python day8.py
```

To let the Research Agent load an existing Day 6 index:

```powershell
python day8.py --with-rag
```

The RAG index is optional. If it is absent or cannot be loaded, the Research
Agent reports that condition in its structured output.

Run the complete offline demonstration without Groq credentials:

```powershell
python day8.py --demo
```

The demo exercises multiple specialists with the fictional sample jobs and
profile. The research specialist reports that local retrieval was not enabled.

## Tests and verification

Day 8 tests use mocked Groq responses and fake RAG stores:

```powershell
python -m pytest -v test_day8.py
```

Run the whole project test suite:

```powershell
python -m pytest -q
```

The tests do not require a Groq API key or make live API calls.

## Limitations and future improvements

- The sample job database and candidate profile are fictional and small.
- Resume analysis uses the hard-coded Day 3 sample profile; it does not parse
  an uploaded resume or represent employment history not explicitly provided.
- Skill roadmaps are general practice suggestions, not personalized courses or
  claims that a candidate has completed training.
- Local research works only with documents previously indexed by Day 6.
- The Coordinator's agent selection and final wording depend on the configured
  Groq model. Validation limits execution but cannot guarantee that generated
  advice is correct.
- Shared state exists for one run and is not persisted as a separate Day 8
  database. Day 4 conversation storage remains available to Day 4/7 but is not
  required for the Day 8 workflow.
- Future improvements could add user-approved profile data, persistence for
  workflow runs, richer agent-to-agent result schemas, and evaluation of
  coordinator decisions.
