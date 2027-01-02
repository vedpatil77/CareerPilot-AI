# Day 5: Advanced Agent Workflows

Day 5 adds an explicit plan-execute-reflect workflow to CareerPilot AI. It
reuses the fictional tools and Groq configuration from earlier days while
keeping all workflow logic in new files.

## Plan-execute-reflect

The workflow has separate stages:

1. **Plan**: Groq creates a small ordered JSON plan of allowed tool tasks.
2. **Validate**: Python validates task IDs, descriptions, tool names,
   arguments, required fields, and unexpected fields.
3. **Execute**: Python runs each task through Day 3's allowlisted
   `execute_tool` dispatcher.
4. **Track**: Every task has `pending`, `completed`, or `failed` status.
5. **Reflect**: Python compares task statuses and actual tool results, collects
   actual missing skills and matched job IDs, and identifies incomplete tasks.
6. **Finalize**: Groq receives the grounded workflow state and writes a report.

The model decides the plan, but Python remains responsible for validation and
execution. Model-generated text can never become arbitrary Python code.

## Reusing Day 3

Day 5 imports `day3.MODEL`, `day3.TOOL_FUNCTIONS`,
`day3.TOOL_ARGUMENTS`, `day3.REQUIRED_ARGUMENTS`, and
`day3.execute_tool`. It therefore uses the existing tools:

- `search_jobs(skill, role)`
- `filter_jobs_by_location(location)`
- `get_candidate_profile()`
- `calculate_skill_match(job_id)`

Plan arguments are normalized and checked again before execution. Tool calls
are serialized to JSON and passed only to the existing Day 3 dispatcher.

## Reusing Day 4

Day 5 imports `day4.ConversationStore` and `day4.trim_history`. It creates or
continues UUID sessions and saves the final user/assistant workflow interaction
through `ConversationStore.save_messages`.

The workflow stores no API key and never adds the system prompt to persistent
conversation history. The normal `careerpilot_memory.json` file remains private
and is ignored by Git.

## How tasks discover job IDs

Some plans include a real job ID. Others use `$job_ids`, a safe workflow
placeholder. After search or location tasks execute, Day 5 records actual job
IDs returned by those tools. It can intersect consecutive job-search results,
then expand `$job_ids` into one actual `calculate_skill_match` call per ID.

This prevents the planner from inventing IDs. If no actual IDs are available,
the comparison task is marked failed.

## Architecture

```mermaid
flowchart TD
    U[Career goal] --> P[Create JSON plan]
    P --> V[Validate task names and arguments]
    V --> E[Execute allowlisted Day 3 tasks]
    E --> T[Update pending/completed/failed states]
    T --> R[Reflect on actual tool results]
    R --> F[Generate grounded final report]
    F --> M[Day 4 ConversationStore]
    M --> U
```

## Important functions

- `WorkflowState`: tracks session ID, request, tasks, tool results, job IDs,
  step count, and maximum allowed steps.
- `create_plan(client, user_request)`: asks Groq for a JSON workflow plan.
- `validate_task_plan(plan)`: validates and normalizes model-generated tasks.
- `execute_task(state, task, progress_callback)`: executes one task with the
  Day 3 dispatcher and updates status and actual results.
- `execute_workflow(state, progress_callback)`: runs tasks sequentially,
  records progress, and applies the workflow-step limit.
- `reflect_on_results(state)`: identifies completed, failed, and pending work,
  actual missing skills, and matched job IDs.
- `_fallback_final_response(state, reflection)`: produces a truthful report
  using only recorded tool/task data if final Groq generation fails.
- `generate_final_response(client, state, reflection)`: asks Groq to combine
  workflow evidence into readable career guidance.
- `run_workflow(...)`: orchestrates planning, execution, reflection, final
  generation, and Day 4 persistence.
- `main(argv=None)`: provides interactive and demo terminal modes.

## Progress and statuses

Before execution, tasks are `pending`. A successful tool result marks a task
`completed`; an unknown tool, invalid arguments, unknown job ID, missing job
IDs, or step limit marks it `failed`.

The console prints progress after planning, as tasks complete, after execution,
and after reflection. The workflow stops at 12 tool steps by default.

## Practical example

For:

> Find remote AI Engineer jobs, compare my skills with them, identify my skill
> gaps, and suggest what I should learn next.

The plan may search for AI Engineer roles, filter remote locations, compare
the actual returned job IDs, and inspect the candidate profile if useful.
The reflection extracts missing skills only from `calculate_skill_match`
results. The final report explains the completed and incomplete tasks and
learning suggestions based on those recorded gaps.

## Run and test

Set `GROQ_API_KEY` in `.env`, then run:

```powershell
python day5.py
python day5.py --demo
python day5.py --session-id YOUR_SESSION_ID
python day5.py --history-limit 30
```

The demo is optional and makes live Groq calls only when API key/network access
are available.

Run all offline tests:

```powershell
python -m pytest -q
```

Day 5 tests mock planning and final Groq responses and use temporary Day 4
memory directories.

## Limitations

- Plans are limited to 8 tasks and workflows to 12 tool steps.
- Skill matching is exact, case-insensitive name matching; it does not
  understand synonyms or proficiency depth.
- Tool data remains fictional and local.
- No live job-board integration, resume upload, or application submission is
  implemented.
- Model planning can return low-quality or incomplete plans, so validation
  and reflection protect execution but cannot guarantee a useful career plan.
