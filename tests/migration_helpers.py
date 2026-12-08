"""Drive the migration ladder against a test home, committing its document and effects."""

import copy


def run_migrations(current_ver, results, quiet):
    from hermes_cli.config import _persist_migration, read_raw_config
    from hermes_cli.config_migrations import finish_migration_effects, run_migrations as transform

    effects = []
    original = read_raw_config()
    document = transform(current_ver, results, quiet, config=copy.deepcopy(original), effects=effects)
    finish_migration_effects(effects, results)
    if document != original:
        _persist_migration(document)
    return document
