"""Which caches the child processes Hermes spawns outside the PM layer use.

PM redirects the caches of the tools it drives itself (``pm.environment`` and
:mod:`pm.packages` child environments), but child processes spawned outside that
layer inherit their tools' default cache locations — on a relocated install those
land on the system drive the user moved Hermes off of (#169376).
"""

from __future__ import annotations

TOOL_CACHE_DIRS = (
    # cache/uv mirrors pm.packages.uv_cache_path() (same anchor function, same
    # layout), computed from the child env so a per-profile child root stays
    # consistent with its own home. The equivalence is assert-tested.
    ("UV_CACHE_DIR", "uv"),
    ("PIP_CACHE_DIR", "pip"),
    ("npm_config_cache", "npm"),
    ("ELECTRON_CACHE", "electron"),
)


def relocated_cache_env(env: dict[str, str]) -> dict[str, str]:
    """Point a generic child's package-manager caches at the Hermes cache root.

    Apply to the environment dict a spawned child will receive, when its
    ``HERMES_HOME`` differs from the platform default home: redirect the uv, pip and
    npm caches plus Electron's download cache into the same Hermes-owned ``cache/``
    layout PM anchors its own caches to, so relocated installs keep their
    package-manager cache growth on the drive Hermes itself was moved to. A value
    already present wins, so a caller that manages a cache itself is untouched; a
    missing or non-relocated home leaves the environment completely alone.
    """
    from hermes_constants import _get_platform_default_hermes_home, get_default_hermes_root

    home = (env.get("HERMES_HOME") or "").strip()
    if not home:
        return env
    try:
        root = get_default_hermes_root(home=home)
        # _hermes_root_of collapses a home under the native home to the native home,
        # so equality here means the child's home IS the platform default.
        if root == _get_platform_default_hermes_home():
            return env
    except (OSError, RuntimeError, ValueError):
        # An unreadable home is not a relocation; keep the tools' defaults.
        return env
    for name, tool in TOOL_CACHE_DIRS:
        env.setdefault(name, str(root / "cache" / tool))
    return env
