"""Whether a run's output has a folder of its own to be saved in."""

import logging

from utils.path_component import safe_path_component

logger = logging.getLogger(__name__)


def folder_refused(job_id: str) -> bool:
    """True, with a warning, when *job_id* cannot name an output folder. ``jobs.json`` is not validated
    on load, so such a job still runs: only its saved file is skipped, never its result or delivery."""
    try:
        safe_path_component(job_id, what="cron job id for output path")
    except ValueError as exc:
        logger.warning("Job %r: run output is not saved: %s", job_id, exc)
        return True
    return False
