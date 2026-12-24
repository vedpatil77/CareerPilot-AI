import argparse
import json
import os
import sys

from dotenv import load_dotenv
from groq import APIError, Groq

load_dotenv()

MODEL = "openai/gpt-oss-20b"
MAX_TOOL_ROUNDS = 5

# Fictional sample data for learning and demonstration only.
JOBS = [
    {
        "job_id": "JOB-001",
        "title": "AI Engineer",
        "company": "Northstar Labs",
        "location": "Austin, TX",
        "skills": ["Python", "Machine Learning", "LLMs"],
    },
    {
        "job_id": "JOB-002",
        "title": "Machine Learning Engineer",
        "company": "Blue Oak Analytics",
        "location": "Remote",
        "skills": ["Python", "Deep Learning", "scikit-learn"],
    },
    {
        "job_id": "JOB-003",
        "title": "Python Backend Developer",
        "company": "Copper Cloud",
        "location": "Denver, CO",
        "skills": ["Python", "Flask", "SQL"],
    },
    {
        "job_id": "JOB-004",
        "title": "Data Scientist",
        "company": "Maple Metrics",
        "location": "Boston, MA",
        "skills": ["Python", "Statistics", "Pandas"],
    },
    {
        "job_id": "JOB-005",
        "title": "Generative AI Engineer",
        "company": "Brightpath AI",
        "location": "Remote",
        "skills": ["Python", "LLMs", "NLP"],
    },
]


def _copy_job(job):
    """Return a copy so callers cannot mutate the sample database."""
    copied_job = job.copy()
    copied_job["skills"] = job["skills"].copy()
    return copied_job


def search_jobs(skill="", role=""):
    """Find jobs that match the given skill and/or role text."""
    if not isinstance(skill, str) or not isinstance(role, str):
        raise ValueError("skill and role must be strings.")

    skill_query = skill.strip().casefold()
    role_query = role.strip().casefold()
    matches = []

    for job in JOBS:
        has_skill = not skill_query or any(
            skill_query in required_skill.casefold()
            for required_skill in job["skills"]
        )
        has_role = not role_query or role_query in job["title"].casefold()

        if has_skill and has_role:
            matches.append(_copy_job(job))

    return matches


def get_all_jobs():
    """Return a copy of every fictional sample job."""
    return [_copy_job(job) for job in JOBS]


def count_jobs():
    """Return the number of fictional sample jobs."""
    return len(JOBS)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": (
                "Find fictional sample jobs matching a required skill and/or "
                "job role. Both values are required; use an empty string when "
                "the user did not specify one."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "description": (
                            "Required skill to match, or an empty string if "
                            "the user did not specify a skill."
                        ),
                    },
                    "role": {
                        "type": "string",
                        "description": (
                            "Job title text to match, or an empty string if "
                            "the user did not specify a role."
                        ),
                    },
                },
                "required": ["skill", "role"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_all_jobs",
            "description": "Return all fictional sample job listings.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_jobs",
            "description": "Count all fictional sample job listings.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "search_jobs": search_jobs,
    "get_all_jobs": get_all_jobs,
    "count_jobs": count_jobs,
}

TOOL_ARGUMENTS = {
    "search_jobs": {"skill", "role"},
    "get_all_jobs": set(),
    "count_jobs": set(),
}


def execute_tool(tool_name, raw_arguments):
    """Validate a requested tool and its JSON arguments before execution."""
    if not isinstance(tool_name, str):
        return {"error": "Tool name must be a string."}

    function = TOOL_FUNCTIONS.get(tool_name)
    if function is None:
        return {"error": "Unknown tool name."}

    try:
        arguments = (
            json.loads(raw_arguments)
            if isinstance(raw_arguments, str)
            else raw_arguments
        )
    except json.JSONDecodeError:
        return {"error": "Tool arguments are not valid JSON."}

    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object."}

    allowed_arguments = TOOL_ARGUMENTS[tool_name]
    if set(arguments) != allowed_arguments:
        return {
            "error": (
                "Invalid arguments. Expected exactly: "
                + ", ".join(sorted(allowed_arguments))
                + "."
            )
        }

    if tool_name == "search_jobs":
        if not all(isinstance(value, str) for value in arguments.values()):
            return {"error": "The skill and role arguments must be strings."}
        return function(skill=arguments["skill"], role=arguments["role"])

    return function()


SYSTEM_PROMPT = """You are CareerPilot AI, a job-search assistant.
Use the provided tools for questions about available jobs. Do not invent job
listings. The job data is fictional sample data for learning and demonstration.
For search_jobs, pass both required string arguments and use an empty string
when the user did not specify a skill or role. Summarize tool results clearly.
"""


def run_agent(user_input, max_tool_rounds=MAX_TOOL_ROUNDS):
    """Run the Groq tool-calling loop and return (answer, requested tool names)."""
    if not isinstance(user_input, str) or not user_input.strip():
        return "Please enter a non-empty job query.", []
    if (
        not isinstance(max_tool_rounds, int)
        or isinstance(max_tool_rounds, bool)
        or max_tool_rounds < 0
    ):
        return "The tool-round limit must be a non-negative integer.", []
    if not os.getenv("GROQ_API_KEY"):
        return "GROQ_API_KEY is missing. Add it to your .env file.", []

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    requested_tools = []
    completed_tool_rounds = 0

    while True:
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except APIError as error:
            return "Groq API error: {}".format(error), requested_tools

        if not response.choices:
            return "Groq returned no response choices.", requested_tools

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls or []

        if not tool_calls:
            if not assistant_message.content:
                return "Groq returned an empty final response.", requested_tools
            return assistant_message.content, requested_tools

        if completed_tool_rounds >= max_tool_rounds:
            return (
                "Maximum of {} tool-call rounds reached.".format(
                    max_tool_rounds
                ),
                requested_tools,
            )

        messages.append(assistant_message.model_dump(exclude_none=True))

        for tool_call in tool_calls:
            function_call = getattr(tool_call, "function", None)
            tool_name = getattr(function_call, "name", None)
            if not isinstance(tool_name, str):
                tool_name = ""
            requested_tools.append(tool_name)

            tool_call_id = getattr(tool_call, "id", None)
            if not tool_call_id:
                return "Groq returned a tool call without an ID.", requested_tools

            raw_arguments = getattr(function_call, "arguments", None)
            result = execute_tool(tool_name, raw_arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": tool_name,
                    "content": json.dumps(result),
                }
            )

        completed_tool_rounds += 1


DEMO_QUERIES = [
    "Find AI Engineer jobs requiring Python.",
    "Show all available jobs.",
    "How many jobs are available?",
    "Find Machine Learning Engineer jobs requiring Python.",
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run CareerPilot AI's Day 2 Groq tool-calling demo."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the four documented sample queries.",
    )
    args = parser.parse_args()
    queries = DEMO_QUERIES if args.demo else [input("What jobs are you looking for? ")]

    for query in queries:
        print("\nUser: {}".format(query))
        answer, requested_tools = run_agent(query)
        print(
            "Tools requested: {}".format(
                ", ".join(requested_tools) if requested_tools else "none"
            )
        )
        print("CareerPilot AI: {}".format(answer))


if __name__ == "__main__":
    main()
