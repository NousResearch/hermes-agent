"""The uap13:AutoUpdate facts of single-architecture ``.msixbundle`` files.

The Windows bundle job reads them from the signed bundles it just built (``record``, this module's
CLI) and stages them in the windows-universal handoff as ``VERDICT_NAME``. Candidate assembly
downloads only metadata, never the multi-GB bundles, so it judges those facts (``attested``) against
the release's own feed and bundle URLs once their digests match the bundles' receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from urllib.parse import unquote

UAP13_XMLNS = "http://schemas.microsoft.com/appx/manifest/uap/windows10/13"
APPINSTALLER_XMLNS = "http://schemas.microsoft.com/appx/appinstaller/2017/2"
VERDICT_NAME = "windows-autoupdate.json"
VM_PROOFS_PATH = Path(__file__).with_name("windows_vm_proofs.json")
ARCHES = ("x64", "arm64")
_UNSET = object()


def _extract_uap13_appinstaller_path(appx_bytes: bytes) -> str | None:
    """Return the embedded AppInstaller ``File`` path from an MSIX ``AppxManifest.xml``
    only when ``uap13`` uses the exact Windows 10/13 XML namespace AND its declared XML
    prefix appears as a whitespace-delimited token in ``<Package IgnorableNamespaces=...>``."""
    root_ns_prefixes: list[str] = []
    root: ET.Element | None = None
    for event, elem in ET.iterparse(io.BytesIO(appx_bytes), events=("start-ns", "start")):  # noqa: S314 -- release tooling runs on CI's stdlib-only Python and parses our own build artifact
        if event == "start-ns":
            prefix, uri = elem
            if root is None and uri == UAP13_XMLNS and prefix:
                root_ns_prefixes.append(prefix)
        elif root is None:
            root = elem
    if root is None or not root_ns_prefixes:
        return None
    ignorable_tokens = set((root.get("IgnorableNamespaces") or "").split())
    if not any(prefix in ignorable_tokens for prefix in root_ns_prefixes):
        return None
    auto = root.find(f"{{*}}Properties/{{{UAP13_XMLNS}}}AutoUpdate/{{{UAP13_XMLNS}}}AppInstaller")
    rel_file = auto.get("File", "") if auto is not None else ""
    return rel_file.replace("\\", "/").lstrip("/") if rel_file else None


def _find_opc_zip_member(archive: zipfile.ZipFile, logical_name: str) -> str | None:
    """Resolve a manifest-declared OPC part name inside an MSIX / MSIXBundle ZIP.

    MakeAppx percent-encodes characters such as ``+`` (``%2B``) and spaces (``%20``)
    in ZIP member names while keeping literal characters in ``AppxBundleManifest.xml``
    and ``AppxManifest.xml``.
    """
    target = logical_name.replace("\\", "/").lstrip("/")
    matches = [
        name for name in archive.namelist()
        if unquote(name.replace("\\", "/")).lstrip("/").casefold() == target.casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def _makeappx_codecs_only(archive: zipfile.ZipFile) -> bool:
    """MakeAppx stores or deflates every part, so a part in any other codec is malformed, not one to decode."""
    return all(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for info in archive.infolist())


def _identity(element: ET.Element) -> dict:
    return {"name": element.get("Name"), "publisher": element.get("Publisher"), "version": element.get("Version")}


def read(bundle: Path) -> dict | None:
    """The bundle's identity, the architecture of its one application package and the App Installer
    descriptor that package embeds; None when the bundle is unreadable or embeds no ignorable
    ``uap13:AutoUpdate``."""
    try:
        with zipfile.ZipFile(bundle, "r") as outer:
            if not _makeappx_codecs_only(outer):
                return None
            manifest = ET.fromstring(outer.read("AppxMetadata/AppxBundleManifest.xml"))  # noqa: S314 -- release tooling runs on CI's stdlib-only Python and parses our own build artifact
            identity = manifest.find("{*}Identity")
            packages = [p for p in manifest.findall("{*}Packages/{*}Package") if p.get("Type") == "application"]
            inner_logical = packages[0].get("FileName") if len(packages) == 1 else None
            inner_name = _find_opc_zip_member(outer, inner_logical) if inner_logical else None
            if identity is None or not inner_name:
                return None
            with outer.open(inner_name, "r") as raw_inner, zipfile.ZipFile(raw_inner, "r") as inner:
                if not _makeappx_codecs_only(inner):
                    return None
                ai_logical = _extract_uap13_appinstaller_path(inner.read("AppxManifest.xml"))
                ai_member = _find_opc_zip_member(inner, ai_logical) if ai_logical else None
                if not ai_member:
                    return None
                descriptor = ET.fromstring(inner.read(ai_member))  # noqa: S314 -- release tooling runs on CI's stdlib-only Python and parses our own build artifact
    # Unreadable bytes read as no facts, not an aborted job: besides a bad archive or CRC, a
    # member can carry a corrupt deflate stream (zlib.error), an encryption flag (RuntimeError), a
    # non-UTF-8 name (ValueError) or an XML encoding expat lacks (LookupError, ValueError).
    except (OSError, LookupError, RuntimeError, ValueError, zipfile.BadZipFile, zlib.error, ET.ParseError):
        return None
    if descriptor.tag != f"{{{APPINSTALLER_XMLNS}}}AppInstaller":
        return None
    main_bundle = descriptor.find(f"{{{APPINSTALLER_XMLNS}}}MainBundle")
    on_launch = descriptor.find(f"{{{APPINSTALLER_XMLNS}}}UpdateSettings/{{{APPINSTALLER_XMLNS}}}OnLaunch")
    return {
        "identity": _identity(identity),
        "arch": packages[0].get("Architecture"),
        "feed": {
            "uri": descriptor.get("Uri"),
            "version": descriptor.get("Version"),
            "mainBundle": None if main_bundle is None else {**_identity(main_bundle), "uri": main_bundle.get("Uri")},
            "onLaunch": on_launch is not None,
        },
    }


def carries(
    facts: object,
    *,
    expected_feed_uri: str,
    expected_bundle_uri: str,
    expected_identity: str,
    expected_publisher: str,
    expected_version: str,
    expected_arch: str,
) -> bool:
    """True iff *facts* (``read``'s answer, possibly after a JSON round trip) describe a bundle of
    this identity and architecture whose embedded descriptor names exactly *expected_feed_uri* and
    *expected_bundle_uri* and checks on launch."""
    identity = {"name": expected_identity, "publisher": expected_publisher, "version": expected_version}
    return facts == {
        "identity": identity,
        "arch": expected_arch,
        "feed": {
            "uri": expected_feed_uri,
            "version": expected_version,
            "mainBundle": {**identity, "uri": expected_bundle_uri},
            "onLaunch": True,
        },
    }


def attested(verdict: object, *, arch: str, sha256: str, **expected: str) -> bool:
    """True iff *verdict* (``record``'s file) holds facts for the *arch* bundle whose digest is
    *sha256*, the one its receipt binds, and those facts satisfy ``carries`` for *expected*."""
    bundles = verdict.get("bundles") if isinstance(verdict, dict) and verdict.get("schema") == 1 else None
    entry = bundles.get(arch) if isinstance(bundles, dict) else None
    return (isinstance(entry, dict) and entry.get("sha256") == sha256
            and carries(entry.get("facts"), expected_arch=arch, **expected))


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _proof_covers_both_arches(verified_on: object) -> bool:
    if not isinstance(verified_on, list):
        return False
    labels = [item for item in verified_on if isinstance(item, str) and item.strip()]
    return any(label.endswith("-x64") for label in labels) and any(label.endswith("-arm64") for label in labels)


def load_vm_proofs(path: Path = VM_PROOFS_PATH) -> dict | None:
    """Load the reviewed VM-verification registry; unreadable or invalid JSON fails closed as None."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _receipt_arch_digests(manifest: dict) -> dict[str, str] | None:
    files = manifest.get("files")
    if not isinstance(files, list):
        return None
    found: dict[str, list[str]] = {arch: [] for arch in ARCHES}
    for item in files:
        if not isinstance(item, dict):
            continue
        name = item.get("path")
        sha = item.get("sha256")
        if not isinstance(name, str) or name.startswith(("Store-", "HermesLight-")) or not _is_sha256(sha):
            continue
        for arch in ARCHES:
            if name.endswith(f"-win-{arch}.msixbundle"):
                found[arch].append(sha)
    if any(len(found[arch]) != 1 for arch in ARCHES):
        return None
    return {arch: found[arch][0] for arch in ARCHES}


def has_verified_windows_autoupdate(manifest: object, *, proofs: object = _UNSET) -> bool:
    """True iff *manifest* carries valid ``windowsAutoUpdate`` metadata whose exact
    ``(channel, version, x64 sha256, arm64 sha256)`` matches both its own receipted packages/files
    AND a reviewed VM proof covering both architectures.

    Any later candidate with valid XML and a new digest that lacks a matching reviewed VM entry
    returns ``False`` (fail closed), keeping manual download labels and leaving primary aliases
    unadvanced.
    """
    from hermes_cli.update_channel import is_commit_tag
    from scripts.releases.r2 import channel_for_tag

    if not isinstance(manifest, dict):
        return False
    tag = manifest.get("tag")
    if not isinstance(tag, str) or not tag or is_commit_tag(tag):
        return False
    try:
        channel = channel_for_tag(tag)
    except ValueError:
        return False
    if channel not in ("stable", "canary"):
        return False

    record_obj = manifest.get("windowsAutoUpdate")
    if not isinstance(record_obj, dict) or record_obj.get("channel") != channel:
        return False
    version = record_obj.get("version")
    digests = record_obj.get("digests")
    if (
        not isinstance(version, str)
        or not version
        or not isinstance(digests, dict)
        or set(digests) != set(ARCHES)
        or not all(_is_sha256(digests[arch]) for arch in ARCHES)
    ):
        return False

    packages = manifest.get("packages")
    if not isinstance(packages, list):
        return False
    win_by_arch = {
        row.get("arch"): row
        for row in packages
        if isinstance(row, dict) and row.get("platform") == "windows"
    }
    if set(win_by_arch) != set(ARCHES) or any(win_by_arch[arch].get("version") != version for arch in ARCHES):
        return False

    if _receipt_arch_digests(manifest) != digests:
        return False

    registry = load_vm_proofs() if proofs is _UNSET else proofs
    if not isinstance(registry, dict) or registry.get("schema") != 1:
        return False
    entries = registry.get("proofs")
    if not isinstance(entries, list):
        return False
    return any(
        isinstance(entry, dict)
        and entry.get("channel") == channel
        and entry.get("version") == version
        and entry.get("digests") == digests
        and _proof_covers_both_arches(entry.get("verifiedOn"))
        for entry in entries
    )


def record(release_dir: Path) -> dict | None:
    """Write ``VERDICT_NAME`` beside the per-arch bundles: each one's file name, sha256 and facts.

    Nothing is written unless *release_dir* holds exactly one bundle per architecture, so a
    universal-only or Store-only build stages no verdict."""
    bundles = {}
    for arch in ARCHES:
        found = list(release_dir.glob(f"*-win-{arch}.msixbundle"))
        if len(found) != 1:
            return None
        with found[0].open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        bundles[arch] = {"path": found[0].name, "sha256": digest, "facts": read(found[0])}
    verdict = {"schema": 1, "bundles": bundles}
    (release_dir / VERDICT_NAME).write_text(json.dumps(verdict, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return verdict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    record_parser = sub.add_parser("record", help=f"write {VERDICT_NAME} for the per-arch bundles in a directory")
    record_parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    verdict = record(args.release_dir)
    if verdict is None:
        print(f"No per-arch bundle pair in {args.release_dir}; {VERDICT_NAME} not written")
        return
    for arch, entry in verdict["bundles"].items():
        print(f"{arch}: {entry['path']} {entry['sha256']} "
              f"{'carries an App Installer descriptor' if entry['facts'] else 'embeds no readable, ignorable uap13:AutoUpdate'}")


if __name__ == "__main__":
    main()
