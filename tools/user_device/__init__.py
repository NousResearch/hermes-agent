"""The user's own computer as a second place tools act on (``device="user"``).

A Hermes Desktop app connected to a backend on another machine can declare the computer it runs on
(``client.capabilities {device}``, ``tui_gateway/contracts/liveness.py::UserDeviceDescriptor``). An
agent built for a session with such a device gets an optional ``device`` parameter on its
device-capable tools and a "User's computer" system-prompt block; a ``device="user"`` call runs on
that computer through the ``device.*`` server requests to the one declaring connection. The gateway
side (sticky session routes, the targeted requests) is ``gateway/user_device_bridge.py``; this
package is what the tools and the agent need, with no gateway import.

* ``descriptor``: the descriptor's fingerprint (what rebuilds the agent), the build scope that hands
  a session's device to the agent being built, and the host summaries both prompts name.
* ``schema``: the per-agent ``device`` property on copies of the cached tool definitions.
* ``routes``: the :class:`DeviceRoute` protocol, the turn-key → route registry and the device
  environment key a ``device="user"`` call runs under.
* ``dispatch``: the dispatch seam: strip ``device``, authorize, run the tool against the device
  environment, release the grant.
"""
from tools.user_device.descriptor import (
    DEVICE_TOOL_NAMES, current_build_device, device_fingerprint, device_tool_names, user_device_build_scope)
from tools.user_device.dispatch import device_dispatch
from tools.user_device.routes import (
    DeviceRequestError, DeviceRoute, bind_turn_route, current_grant, route_for_env_key, route_for_task,
    unbind_turn_route)
from tools.user_device.schema import apply_device_parameter

__all__ = [
    "DEVICE_TOOL_NAMES", "DeviceRequestError", "DeviceRoute", "apply_device_parameter", "bind_turn_route",
    "current_build_device", "current_grant", "device_dispatch", "device_fingerprint", "device_tool_names",
    "route_for_env_key", "route_for_task", "unbind_turn_route", "user_device_build_scope",
]
