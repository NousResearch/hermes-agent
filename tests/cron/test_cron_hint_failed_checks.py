"""Every cron run is told that a failed check is reported, not answered with [SILENT].

The [SILENT] rule alone let monitoring runs stay quiet when a source could not be reached, so
the user never heard that a check did not run. The job's own rule for failures still wins
("alert only after 3 failures in a row").
"""

import re

from cron.scheduler_prompt import _build_job_prompt


def test_job_prompt_asks_for_failed_checks_to_be_reported_unless_the_job_covers_them():
    prompt = _build_job_prompt({"id": "watch", "name": "watch", "prompt": "Check the three status pages."})

    assert "Check the three status pages." in prompt
    sentences = re.split(r"(?<=[.!?])\s+", prompt.lower())
    assert any(
        "check" in s and "failed" in s and "report" in s and "unless" in s and "job" in s
        for s in sentences
    )
