"""Every cron run is told that a failed or unverified check is not "nothing new".

Without it the [SILENT] instruction let monitoring runs answer [SILENT] when a source could not
be reached, so the user never heard that a check failed (weak-model replay: 12.5% of runs with a
planted failure answered [SILENT]; 5.0% with the clause, and healthy runs still went silent).
"""

from cron.scheduler_prompt import _build_job_prompt


def test_job_prompt_exempts_failed_checks_from_silent():
    prompt = _build_job_prompt({"id": "watch", "name": "watch", "prompt": "Check the three status pages."})

    assert "Check the three status pages." in prompt
    sentences = [s.lower() for s in prompt.replace("\n", " ").split(". ")]
    assert any("[silent]" in s and "failed" in s and "check" in s for s in sentences)
