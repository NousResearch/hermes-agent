"""Repair guidance for an unavailable declared dependency group."""

import importlib.util
import os
import sys
from importlib.metadata import PackageNotFoundError


def missing_optional_deps_message(surface: str, what: str, extra: str) -> str:
    return (
        f"The {surface} can't start: {what} are missing from this install.\n"
        "Run `hermes pm install` to prepare the declared dependencies.\n"
        "If an installed dependency is damaged, run `hermes pm repair`, then restart Hermes."
    )


def smart_app_control_block_message(error: BaseException) -> str | None:
    """Guidance for Windows Smart App Control / Application Control blocking the embedded
    Python runtime's ``_ssl`` module, or ``None`` when *error* is not that case.

    fastapi/uvicorn import ``ssl``; when the policy blocks the ``_ssl`` DLL, the import
    fails with the signature ``DLL load failed ... _ssl`` — and the generic
    missing-deps repair loop above can never fix it, so users looped on repair
    (#63796). The desktop's embedded runtime is the usual victim; the CLI and the
    gateway run on the system Python and stay unaffected.
    """
    message = str(error)
    if "DLL load failed" not in message or "_ssl" not in message:
        return None
    return "\n".join([
        "✗ The embedded Python runtime is blocked by Windows security policy.",
        "",
        "Root cause: Python's SSL module (_ssl) could not be loaded:",
        f"  {message}",
        "",
        "This happens when Windows Smart App Control or an Application Control",
        "policy blocks the embedded Python runtime that ships with Hermes Desktop.",
        "A repair / reinstall loop cannot fix this — the packages are not missing,",
        "the runtime's DLL is being blocked.",
        "",
        "Recovery options:",
        "  1. Use a trusted system Python installation instead of the embedded",
        "     runtime (if your organization allows it).",
        "  2. Ask your IT administrator for an exemption for the Hermes Desktop",
        "     application (Smart App Control / Application Control).",
        "  3. Use the CLI or gateway instead (they use your system Python).",
        "",
        "See https://aka.ms/smartappcontrol for Windows Smart App Control details.",
    ])


def _environment_roots() -> list[str]:
    """Directories whose modules belong to this interpreter's install, not to the user's cwd."""
    import sysconfig

    roots = {os.path.abspath(p) for p in sysconfig.get_paths().values() if p}
    # The Hermes tree itself: an editable install and a checkout both import from here.
    roots.add(os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    return sorted(roots)


def _is_outside_environment(path: str) -> bool:
    path = os.path.abspath(path)
    for root in _environment_roots():
        try:
            if os.path.commonpath([path, root]) == root:
                return False
        except ValueError:  # different drives on Windows
            continue
    return True


def _module_origin(module_name: str) -> str | None:
    """Where ``module_name`` actually lives: loaded copy first, then what an import would find."""
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return getattr(loaded, "__file__", None)
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError, AttributeError):
        return None
    origin = getattr(spec, "origin", None)
    return origin if origin not in (None, "built-in", "frozen") else None


def stray_module_collision_message(error: BaseException) -> str | None:
    """Diagnose a web-stack ``ImportError`` that is not a missing fastapi/uvicorn install.

    ``_require_dashboard_web_deps`` wraps ``import fastapi`` / ``import uvicorn``, so it
    catches every ``ImportError`` the chain raises — a ``PackageNotFoundError`` included,
    since that subclasses ``ModuleNotFoundError``. A stray module shadowing an installed
    distribution then produced the missing-deps repair message and sent the user after a
    repair that could not help (``~/email_validator.py`` → pydantic's
    ``import_email_validator()`` imports it, then ``importlib.metadata.version`` finds no
    ``email-validator`` distribution: the backend dies before it binds).

    Returns ``None`` when the error is the case the generic guidance is written for — a
    ``ModuleNotFoundError`` naming ``fastapi``/``uvicorn`` itself — or when no shadow can
    be shown, so the caller keeps its existing wording instead of guessing. Anything it
    does return states only what was measured: the exception, and the path a module
    resolves to when that path lies outside this interpreter's environment.
    """
    if getattr(error, "name", None) in {"fastapi", "uvicorn"}:
        return None

    if isinstance(error, PackageNotFoundError):
        dist = getattr(error, "name", None) or ""
        module_name = dist.replace("-", "_").replace(".", "_")
        lines = [
            "The dashboard can't start: its web stack raised "
            f"{type(error).__name__}: {error}",
            f"That is not the missing-fastapi case — a module for '{dist}' is importable while no "
            f"distribution of that name is installed, so it came from somewhere other than an installed distribution.",
        ]
        origin = _module_origin(module_name) if module_name else None
        if origin and _is_outside_environment(origin):
            lines.append(f"  {module_name} ← {os.path.abspath(origin)}")
            lines.append("Move or rename that file, or start Hermes from another directory, then retry.")
        elif origin:
            lines.append(f"  {module_name} resolves to {os.path.abspath(origin)}")
        else:
            lines.append(f"  {module_name} is not importable; check sys.path for a stray entry.")
        return "\n".join(lines)

    name = getattr(error, "name", None)
    if name:
        origin = _module_origin(name)
        if origin and _is_outside_environment(origin):
            return "\n".join([
                "The dashboard can't start: importing its web stack raised "
                f"{type(error).__name__}: {error}",
                f"'{name}' is loaded from outside the interpreter's environment:",
                f"  {name} ← {os.path.abspath(origin)}",
                "A file there shadows the installed module of the same name. Move or rename it and retry.",
            ])
    return None
