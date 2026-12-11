from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.21.7', '0.22.0', steps=steps('0.22.0'), markers=(), notices=())
