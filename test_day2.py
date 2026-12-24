import unittest

import day2


class JobToolTests(unittest.TestCase):
    def test_search_jobs_matches_skill_and_role(self):
        results = day2.search_jobs(skill="python", role="machine learning")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["job_id"], "JOB-002")

    def test_search_jobs_accepts_one_filter(self):
        results = day2.search_jobs(skill="", role="AI Engineer")

        self.assertEqual(
            [job["job_id"] for job in results],
            ["JOB-001", "JOB-005"],
        )

    def test_get_all_jobs_and_count(self):
        self.assertEqual(len(day2.get_all_jobs()), 5)
        self.assertEqual(day2.count_jobs(), 5)

    def test_returned_jobs_do_not_mutate_sample_database(self):
        returned_job = day2.get_all_jobs()[0]
        returned_job["skills"].append("Changed")

        self.assertNotIn("Changed", day2.get_all_jobs()[0]["skills"])

    def test_execute_tool_validates_name_and_arguments(self):
        self.assertEqual(
            day2.execute_tool("count_jobs", "{}"),
            5,
        )
        self.assertIn(
            "error",
            day2.execute_tool("not_a_tool", "{}"),
        )
        self.assertIn(
            "error",
            day2.execute_tool("count_jobs", '{"unexpected": true}'),
        )
        self.assertIn(
            "error",
            day2.execute_tool("search_jobs", '{"skill": 42, "role": ""}'),
        )
        self.assertIn(
            "error",
            day2.execute_tool("get_all_jobs", "not-json"),
        )


if __name__ == "__main__":
    unittest.main()
