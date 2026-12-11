from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.23.0', '0.23.1', steps=steps('0.23.1'), markers=(), notices=())
