
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

candidate_profile = """
Education: B.Tech in Computer Science - Artificial Intelligence
Experience: Fresher

Skills:
- Python
- Machine Learning
- Deep Learning
- Flask
- SQL
- HTML, CSS, JavaScript

Projects:
- AI-powered Medication Management System
- Car Hitching Application using Python Flask

Career Goal: AI Engineer / Machine Learning Engineer
"""

job_description = input("Paste the job description: ")

instructions = """
You are CareerPilot AI, an intelligent job analysis assistant.

Your task is to analyse a candidate's suitability for a job.

Compare the candidate profile with the job description.

Provide:

1. Job role summary
2. Required technical skills
3. Matching skills
4. Missing skills
5. Candidate strengths
6. Areas of improvement
7. Suitability score out of 100
8. Final recommendation: Apply, Improve Skills, or Not Suitable.
9. Give 5 interview questions based on the job description and candidate profile.

Be honest. Do not invent candidate experience.
Do not assume that a missing skill means the candidate cannot learn it.
"""

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": f"""
            CANDIDATE PROFILE:
            {candidate_profile}

            JOB DESCRIPTION:
            {job_description}
            """
        }
    ]
)

print(response.choices[0].message.content)
