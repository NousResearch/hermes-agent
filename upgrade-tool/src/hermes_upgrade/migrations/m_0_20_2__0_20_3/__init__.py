from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.20.2', '0.20.3', steps=steps('0.20.3'), markers=(), notices=())
