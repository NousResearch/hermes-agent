from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('1.0.1', '1.0.2', steps=steps('1.0.2'), markers=(), notices=())
