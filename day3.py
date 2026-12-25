import argparse
import copy
import json
import os
import sys

from dotenv import load_dotenv
from groq import APIError, Groq

import day2

load_dotenv()

MODEL = day2.MODEL
MAX_TOOL_ROUNDS = 5

CANDIDATE_PROFILE = {
    "education": "B.Tech in Computer Science - Artificial Intelligence",
    "skills": [
        "Python",
        "Machine Learning",
        "Deep Learning",
        "Flask",
        "SQL",
        "HTML",
        "CSS",
        "JavaScript",
    ],
    "projects": [
        "AI-powered Medication Management System",
        "Car Hitching Application using Python Flask",
    ],
    "career_goal": "AI Engineer / Machine Learning Engineer",
}


def search_jobs(skill="", role=""):
    """Search fictional Day 2 job listings by skill and/or title."""
    if not isinstance(skill, str) or not isinstance(role, str):
        raise ValueError("skill and role must be strings.")
    return day2.search_jobs(skill=skill, role=role)


def filter_jobs_by_location(location=""):
    """Filter fictional jobs by location; an empty location returns all jobs."""
    if not isinstance(location, str):
        raise ValueError("location must be a string.")

    location_query = location.strip().casefold()
    return [
        job
        for job in day2.get_all_jobs()
        if not location_query
        or location_query in job["location"].casefold()
    ]


def get_candidate_profile():
    """Return a copy of the sample candidate profile."""
    return copy.deepcopy(CANDIDATE_PROFILE)


def calculate_skill_match(job_id):
    """Compare a sample job's required skills with the candidate profile."""
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string.")

    normalized_job_id = job_id.strip().casefold()
    job = next(
        (
            item
            for item in day2.get_all_jobs()
            if item["job_id"].casefold() == normalized_job_id
        ),
        None,
    )
    if job is None:
        return {"error": "Unknown job ID: {}".format(job_id.strip())}

    candidate_skills = {
        skill.strip().casefold()
        for skill in CANDIDATE_PROFILE["skills"]
    }
    matching_skills = [
        skill for skill in job["skills"] if skill.casefold() in candidate_skills
    ]
    missing_skills = [
        skill for skill in job["skills"] if skill.casefold() not in candidate_skills
    ]
    required_count = len(job["skills"])
    match_percentage = (
        round(len(matching_skills) / required_count * 100)
        if required_count
        else 0
    )

    return {
        "job_id": job["job_id"],
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "match_percentage": match_percentage,
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": (
                "Search fictional jobs by required skill and/or job title. "
                "Use an empty string for either filter when unspecified."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "description": "Required skill filter; optional.",
                    },
                    "role": {
                        "type": "string",
                        "description": "Job title text filter; optional.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_jobs_by_location",
            "description": (
                "Filter fictional jobs by location, such as Remote or Austin. "
                "An empty string returns all jobs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Location text to match; optional.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_candidate_profile",
            "description": (
                "Return the sample candidate's education, skills, projects, "
                "and career goal."
            ),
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
            "name": "calculate_skill_match",
            "description": (
                "Compare the sample candidate's skills with one job's required "
                "skills. Returns matching skills, missing skills, and a "
                "percentage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "ID of a fictional sample job.",
                    }
                },
                "required": ["job_id"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "search_jobs": search_jobs,
    "filter_jobs_by_location": filter_jobs_by_location,
    "get_candidate_profile": get_candidate_profile,
    "calculate_skill_match": calculate_skill_match,
}

TOOL_ARGUMENTS = {
    "search_jobs": {"skill", "role"},
    "filter_jobs_by_location": {"location"},
    "get_candidate_profile": set(),
    "calculate_skill_match": {"job_id"},
}

REQUIRED_ARGUMENTS = {
    "search_jobs": set(),
    "filter_jobs_by_location": set(),
    "get_candidate_profile": set(),
    "calculate_skill_match": {"job_id"},
}


def execute_tool(tool_name, raw_arguments):
    """Validate a tool request and dispatch only to an allowlisted function."""
    if not isinstance(tool_name, str) or tool_name not in TOOL_FUNCTIONS:
        return {"error": "Unknown tool name."}

    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return {"error": "Tool arguments are not valid JSON."}
    else:
        arguments = raw_arguments

    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object."}
    if not all(isinstance(name, str) for name in arguments):
        return {"error": "Tool argument names must be strings."}

    supplied_arguments = set(arguments)
    allowed_arguments = TOOL_ARGUMENTS[tool_name]
    if supplied_arguments - allowed_arguments:
        return {
            "error": "Unexpected arguments: {}.".format(
                ", ".join(sorted(supplied_arguments - allowed_arguments))
            )
        }

    missing_arguments = REQUIRED_ARGUMENTS[tool_name] - supplied_arguments
    if missing_arguments:
        return {
            "error": "Missing required arguments: {}.".format(
                ", ".join(sorted(missing_arguments))
            )
        }

    if not all(isinstance(value, str) for value in arguments.values()):
        return {"error": "All tool arguments must be strings."}
    if tool_name == "calculate_skill_match" and not arguments["job_id"].strip():
        return {"error": "job_id must be a non-empty string."}

    try:
        return TOOL_FUNCTIONS[tool_name](**arguments)
    except ValueError as error:
        return {"error": str(error)}


SYSTEM_PROMPT = """You are CareerPilot AI, a career assistant that can use
several tools. Choose only the tools needed to answer the user's request.
You may request multiple independent tools together, or request more tools
after reviewing earlier results. For skill comparisons, use job IDs returned
by job-search tools and retrieve the candidate profile when it helps explain
the comparison. Combine tool results into one clear answer. Never invent job
listings, candidate details, or match results. All jobs and candidate details
are fictional/sample data. Do not claim to search real job boards.
"""


def _read_tool_calls(response):
    """Extract a well-formed assistant message and its tool calls."""
    try:
        choices = response.choices
        if not choices:
            return None, None
        assistant_message = choices[0].message
        tool_calls = assistant_message.tool_calls or []
        assistant_payload = assistant_message.model_dump(exclude_none=True)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None, None

    if not isinstance(assistant_payload, dict):
        return None, None
    return assistant_message, (tool_calls, assistant_payload)


def run_agent(user_input, max_tool_rounds=MAX_TOOL_ROUNDS):
    """Run the multi-tool agent and return (answer, requested tool names)."""
    if not isinstance(user_input, str) or not user_input.strip():
        return "Please enter a non-empty career query.", []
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
    if not os.getenv("GROQ_API_KEY"):
        return "GROQ_API_KEY is missing. Add it to your .env file.", []

    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    except APIError as error:
        return "Groq API error: {}".format(error), []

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

        assistant_message, extracted = _read_tool_calls(response)
        if assistant_message is None:
            return "Groq returned a malformed response.", requested_tools

        tool_calls, assistant_payload = extracted
        if not tool_calls:
            content = getattr(assistant_message, "content", None)
            if not isinstance(content, str) or not content:
                return "Groq returned an empty or invalid final response.", requested_tools
            return content, requested_tools

        if completed_tool_rounds >= max_tool_rounds:
            return (
                "Maximum of {} tool-call rounds reached.".format(
                    max_tool_rounds
                ),
                requested_tools,
            )

        validated_calls = []
        for tool_call in tool_calls:
            try:
                tool_call_id = tool_call.id
                function_call = tool_call.function
                tool_name = function_call.name
                raw_arguments = function_call.arguments
            except AttributeError:
                return "Groq returned a malformed tool call.", requested_tools

            if not isinstance(tool_call_id, str) or not tool_call_id:
                return "Groq returned a tool call without a valid ID.", requested_tools
            if not isinstance(tool_name, str):
                return "Groq returned a tool call without a valid name.", requested_tools
            validated_calls.append((tool_call_id, tool_name, raw_arguments))

        messages.append(assistant_payload)
        for tool_call_id, tool_name, raw_arguments in validated_calls:
            requested_tools.append(tool_name)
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
    "Find remote AI Engineer jobs and tell me how well my skills match each job.",
    "Find Python jobs and compare my skills.",
    "Show my candidate profile.",
    "Find jobs that require Python.",
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run CareerPilot AI's Day 3 multi-tool agent."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the four documented sample queries.",
    )
    args = parser.parse_args()
    queries = (
        DEMO_QUERIES
        if args.demo
        else [input("What career information are you looking for? ")]
    )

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
