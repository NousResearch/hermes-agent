"""Hermes execution environment backends: one BaseEnvironment ABC for running shell commands
in a specific context (local, Docker, SSH, Modal direct/Nous-managed, Daytona, Vercel Sandbox;
plugin backends register through ``agent.terminal_env_registry``). ``terminal_tool._create_environment``
selects the backend from TERMINAL_ENV."""

from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)

from terminal_backends.environment import BaseEnvironment

__all__ = ["BaseEnvironment"]
