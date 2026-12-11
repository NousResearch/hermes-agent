from hermes_upgrade.engine.api import Migration
from hermes_upgrade.passes.registry import steps

MIGRATION = Migration('0.23.5', '0.23.6', steps=steps('0.23.6'), markers=(), notices=())
