"""GUI and watch-match local automation: unviewed process exits resume the parent; watch matches write a note."""
from tests.gateway.test_local_automation import _probe


def test_local_gui_completion_without_an_observer_resumes_the_parent(tmp_path):
    _probe(tmp_path, 'gui')


def test_local_watch_match_without_an_observer_is_a_note(tmp_path):
    _probe(tmp_path, 'watch')
