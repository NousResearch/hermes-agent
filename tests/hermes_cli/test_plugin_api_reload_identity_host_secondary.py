"""The naming-corpus property test of ``test_plugin_api_reload_identity`` in the host secondary mode."""
from tests.hermes_cli.test_plugin_api_reload_identity import corpus_test, daemon  # daemon: the fixture

test_a_command_reloads_the_plugin_it_changed_and_no_other = corpus_test("host secondary")
