"""Admission against a dependency environment owned by a Nix package.

A Nix package's Python environment is its store closure: immutable, and built from a lockfile and
a source tree the installed package does not carry. The shared package-environment machinery lives
in ``pm.package_admission``; the Nix stamp names the import path its build closed over.
"""
from __future__ import annotations

from pm.package_admission import PackageEnvironment, _executing_stamp

REMEDY = ("add them to the Nix package (extraPythonPackages for plugin requirements, "
          "extraDependencyGroups for Hermes extras) and rebuild; nothing was changed")

# Compatibility name for the generic package environment.
NixPackage = PackageEnvironment


def nix_package() -> PackageEnvironment | None:
    """The Nix package PM serves, or None when the tree it serves is any other install."""
    from pm.package import InstallError

    stamp = _executing_stamp()
    if stamp is None or stamp.get("distribution") != "nix":
        return None
    path = stamp.get("pythonPath")
    if not isinstance(path, list) or not path or not all(isinstance(entry, str) and entry for entry in path):
        raise InstallError("venv", "this Nix package's install stamp names no Python import path",
                           "rebuild the package")
    return PackageEnvironment(tuple(path))
