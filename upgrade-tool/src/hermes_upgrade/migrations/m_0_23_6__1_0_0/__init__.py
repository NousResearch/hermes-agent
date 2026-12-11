from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.23.6', '1.0.0', steps=steps('1.0.0'), markers=(), notices=())
