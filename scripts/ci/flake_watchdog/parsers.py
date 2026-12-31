"""Report parsers for Playwright JSON, pytest JUnit XML, and Actions artifact zips."""

from __future__ import annotations

import io
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.ci.flake_watchdog.models import CollectionResult, Outcome, TestObservation
from scripts.ci.test_quarantine import DESKTOP_CORE_PREFIX, norm_nodeid

_MAX_MEMBER_BYTES = 15 * 1024 * 1024


def _normalize_desktop_file(raw_file: str) -> str:
    clean = raw_file.replace("\\", "/").lstrip("./")
    if clean.startswith(DESKTOP_CORE_PREFIX):
        return clean
    if clean.startswith("e2e/core/"):
        return f"apps/desktop/{clean}"
    return f"{DESKTOP_CORE_PREFIX}{clean}"


def _playwright_items(obj: dict[str, Any], key: str) -> tuple[list[dict[str, Any]], int]:
    """Keep usable siblings while counting malformed entries or containers as missing telemetry."""
    items = obj.get(key, [])
    if not isinstance(items, list):
        return [], 1
    valid = [item for item in items if isinstance(item, dict)]
    return valid, len(items) - len(valid)


def _classify_playwright_test(test_obj: dict[str, Any], results: list[dict[str, Any]]) -> Outcome | None:
    expected = str(test_obj.get("expectedStatus") or "")
    status = str(test_obj.get("status") or "")
    if expected == "skipped" or status == "skipped":
        return None
    if status == "flaky":
        return "flaky"
    if status == "expected":
        return "passed"
    if status == "unexpected":
        return "failed"

    statuses = [str(r.get("status") or "") for r in results]
    non_skipped = [s for s in statuses if s and s != "skipped"]
    if not non_skipped:
        return None
    has_pass = any(s == "passed" for s in non_skipped)
    has_fail = any(s in ("failed", "timedOut", "interrupted") for s in non_skipped)
    if has_pass and has_fail:
        return "flaky"
    return "passed" if has_pass else "failed"


def _walk_playwright_spec(
    spec: dict[str, Any],
    *,
    ancestors: tuple[str, ...],
    inherited_file: str,
    run_id: str,
    suite_name: str,
    timestamp: str,
    head_sha: str,
    out: list[TestObservation],
) -> int:
    spec_file = str(spec.get("file") or inherited_file)
    spec_title = str(spec.get("title") or "").strip()
    tests, failures = _playwright_items(spec, "tests")
    for test_obj in tests:
        results, malformed = _playwright_items(test_obj, "results")
        failures += malformed
        if not spec_file or not spec_title:
            continue
        outcome = _classify_playwright_test(test_obj, results)
        if outcome is not None:
            full_title = " › ".join((*ancestors, spec_title))
            out.append(
                TestObservation(
                    suite=suite_name,
                    test_id=f"{_normalize_desktop_file(spec_file)}::{full_title}",
                    run_id=run_id,
                    outcome=outcome,
                    timestamp=timestamp,
                    head_sha=head_sha,
                )
            )
    return failures


def _walk_playwright_suite(
    suite_obj: dict[str, Any],
    *,
    ancestors: tuple[str, ...],
    inherited_file: str,
    run_id: str,
    suite_name: str,
    timestamp: str,
    head_sha: str,
    out: list[TestObservation],
) -> int:
    file_attr = str(suite_obj.get("file") or inherited_file or "")
    title = str(suite_obj.get("title") or "").strip()
    is_file_title = bool(title) and (
        title == file_attr or title == Path(file_attr).name or title.endswith(".spec.ts")
    )
    next_ancestors = ancestors if (not title or is_file_title) else (*ancestors, title)
    specs, failures = _playwright_items(suite_obj, "specs")
    children, malformed = _playwright_items(suite_obj, "suites")
    failures += malformed
    for spec in specs:
        failures += _walk_playwright_spec(
            spec,
            ancestors=next_ancestors,
            inherited_file=file_attr,
            run_id=run_id,
            suite_name=suite_name,
            timestamp=timestamp,
            head_sha=head_sha,
            out=out,
        )
    for child in children:
        failures += _walk_playwright_suite(
            child,
            ancestors=next_ancestors,
            inherited_file=file_attr,
            run_id=run_id,
            suite_name=suite_name,
            timestamp=timestamp,
            head_sha=head_sha,
            out=out,
        )
    return failures


def _parse_playwright_report(
    data: object,
    *,
    run_id: str,
    suite: str = "desktop-core-e2e",
    timestamp: str = "",
    head_sha: str = "",
) -> CollectionResult:
    # Empty suites is a valid report; the absence of the required root list is not.
    if not isinstance(data, dict) or not isinstance(data.get("suites"), list):
        return CollectionResult(observations=(), failures=1)
    out: list[TestObservation] = []
    roots, failures = _playwright_items(data, "suites")
    errors = data.get("errors", [])
    # Errors outside any test represent missing telemetry (the workflow clears the
    # one a proven all-quarantined shard leaves).
    failures += len(errors) if isinstance(errors, list) else 1
    for root_suite in roots:
        failures += _walk_playwright_suite(
            root_suite,
            ancestors=(),
            inherited_file="",
            run_id=run_id,
            suite_name=suite,
            timestamp=timestamp,
            head_sha=head_sha,
            out=out,
        )
    return CollectionResult(observations=tuple(out), reports_parsed=1, failures=failures)


def parse_playwright_json(
    data: object,
    *,
    run_id: str,
    suite: str = "desktop-core-e2e",
    timestamp: str = "",
    head_sha: str = "",
) -> list[TestObservation]:
    """Extract per-test outcomes from a Playwright JSON reporter payload."""
    report = _parse_playwright_report(data, run_id=run_id, suite=suite, timestamp=timestamp, head_sha=head_sha)
    return list(report.observations)


def _junit_properties(elem: ET.Element) -> dict[str, str]:
    props: dict[str, str] = {}
    container = elem.find("properties")
    if container is None:
        return props
    for prop in container.findall("property"):
        name = prop.attrib.get("name", "").strip()
        if name:
            props[name] = prop.attrib.get("value", "")
    return props


def _junit_testcase_nodeid(elem: ET.Element, props: dict[str, str]) -> str | None:
    if props.get("nodeid"):
        return norm_nodeid(props["nodeid"])
    name = (elem.attrib.get("name") or "").strip()
    if not name:
        return None
    classname = (elem.attrib.get("classname") or "").strip()
    file_attr = (elem.attrib.get("file") or "").replace("\\", "/").strip()

    if file_attr:
        mod_prefix = file_attr.removesuffix(".py").replace("/", ".")
        cls_parts: list[str] = []
        if classname and classname != mod_prefix:
            if classname.startswith(mod_prefix + "."):
                suffix = classname[len(mod_prefix) + 1 :]
                cls_parts = [part for part in suffix.split(".") if part]
            else:
                cls_parts = [part for part in classname.split(".") if part and part[0].isupper()]
        return "::".join([file_attr, *cls_parts, name])

    if not classname:
        return None
    parts = [part for part in classname.split(".") if part]
    if not parts:
        return None

    split_idx = len(parts)
    for idx, part in enumerate(parts):
        if part.startswith("test_") or part.endswith("_test"):
            split_idx = idx + 1
            break
    else:
        for idx, part in enumerate(parts):
            if part[0].isupper():
                split_idx = idx
                break
    mod_parts = parts[:split_idx]
    cls_parts = parts[split_idx:]
    if not mod_parts:
        return None
    file_path = "/".join(mod_parts) + ".py"
    return "::".join([file_path, *cls_parts, name])


def _classify_junit_case(elem: ET.Element, props: dict[str, str]) -> Outcome | None:
    has_failure = elem.find("failure") is not None or elem.find("error") is not None
    has_flaky = (
        elem.find("flakyFailure") is not None
        or elem.find("flakyError") is not None
        or elem.attrib.get("status", "").lower() == "flaky"
        or props.get("flaky", "").lower() in ("1", "true", "yes")
    )
    has_skipped = elem.find("skipped") is not None
    if has_skipped and not has_failure and not has_flaky:
        return None
    if has_flaky and not has_failure:
        return "flaky"
    if has_failure:
        return "failed"
    return "passed"


def _parse_junit_root(xml_text: str) -> ET.Element | None:
    if not xml_text.strip():
        return None
    upper = xml_text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        return None
    try:
        return ET.fromstring(xml_text)  # noqa: S314 -- stdlib-only CI watchdog parsing our own pytest JUnit XML (DOCTYPE/ENTITY rejected above)
    except ET.ParseError:
        return None


def _unfinished_files(root: ET.Element) -> int:
    """Files our runner says were cut off before they reported all their tests."""
    count = root.get("unfinished", "0")
    return int(count) if count.isdecimal() else 1


def parse_junit_xml(
    xml_text: str,
    *,
    run_id: str,
    suite: str = "python",
    timestamp: str = "",
    head_sha: str = "",
) -> list[TestObservation]:
    """Extract per-test outcomes from a pytest JUnit XML document."""
    root = _parse_junit_root(xml_text)
    if root is None:
        return []

    out: list[TestObservation] = []
    for elem in root.iter("testcase"):
        props = _junit_properties(elem)
        outcome = _classify_junit_case(elem, props)
        if outcome is None:
            continue
        nodeid = _junit_testcase_nodeid(elem, props)
        if not nodeid:
            continue
        out.append(
            TestObservation(
                suite=suite,
                test_id=nodeid,
                run_id=run_id,
                outcome=outcome,
                timestamp=timestamp,
                head_sha=head_sha,
            )
        )
    return out


def parse_artifact_zip_result(
    blob: bytes,
    *,
    run_id: str,
    timestamp: str = "",
    head_sha: str = "",
) -> CollectionResult:
    """Extract observations from an Actions artifact zip, tracking parse health."""
    observations: list[TestObservation] = []
    reports_parsed = 0
    blocking_reports = 0
    failures = 0
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if info.file_size > _MAX_MEMBER_BYTES:
                    print(f"::warning::run {run_id}: skipping {info.filename}, {info.file_size} bytes unpacked",
                          file=sys.stderr)
                    failures += 1
                    continue
                lower = info.filename.lower()
                if lower.endswith(".json"):
                    raw = zf.read(info)
                    try:
                        payload = json.loads(raw.decode("utf-8-sig"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        failures += 1
                        continue
                    report = _parse_playwright_report(payload, run_id=run_id, timestamp=timestamp, head_sha=head_sha)
                    failures += report.failures
                    reports_parsed += report.reports_parsed
                    if "quarantine" not in lower:
                        blocking_reports += report.reports_parsed
                    observations.extend(report.observations)
                elif lower.endswith(".xml"):
                    raw = zf.read(info)
                    text = raw.decode("utf-8-sig", errors="replace")
                    root = _parse_junit_root(text)
                    if root is None:
                        failures += 1
                        continue
                    failures += _unfinished_files(root)
                    reports_parsed += 1
                    blocking_reports += "quarantine" not in lower
                    observations.extend(
                        parse_junit_xml(text, run_id=run_id, timestamp=timestamp, head_sha=head_sha)
                    )
    except zipfile.BadZipFile:
        return CollectionResult(observations=(), reports_parsed=0, failures=1)
    return CollectionResult(
        observations=tuple(observations),
        reports_parsed=reports_parsed,
        failures=failures,
        blocking_reports=blocking_reports,
    )


def parse_artifact_zip(
    blob: bytes,
    *,
    run_id: str,
    timestamp: str = "",
    head_sha: str = "",
) -> list[TestObservation]:
    """Extract Playwright JSON and JUnit XML observations from an Actions artifact zip."""
    return list(
        parse_artifact_zip_result(blob, run_id=run_id, timestamp=timestamp, head_sha=head_sha).observations
    )


def _infer_run_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    if len(rel.parts) >= 2:
        return rel.parts[0]
    return path.stem


def load_reports_from_paths(
    *,
    reports_dir: Path | None = None,
    playwright_files: Sequence[Path] = (),
    junit_files: Sequence[Path] = (),
) -> CollectionResult:
    """Load Playwright JSON and pytest JUnit XML reports from local files/directories."""
    observations: list[TestObservation] = []
    reports_parsed = 0
    failures = 0
    pw_targets: list[tuple[Path, str]] = [(p, p.stem) for p in playwright_files]
    junit_targets: list[tuple[Path, str]] = [(p, p.stem) for p in junit_files]

    if reports_dir is not None and reports_dir.is_dir():
        for path in sorted(reports_dir.rglob("*")):
            if not path.is_file():
                continue
            run_id = _infer_run_id(path, reports_dir)
            if path.suffix.lower() == ".json":
                pw_targets.append((path, run_id))
            elif path.suffix.lower() == ".xml":
                junit_targets.append((path, run_id))

    for path, run_id in pw_targets:
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            failures += 1
            continue
        report = _parse_playwright_report(payload, run_id=run_id)
        failures += report.failures
        reports_parsed += report.reports_parsed
        observations.extend(report.observations)

    for path, run_id in junit_targets:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            failures += 1
            continue
        root = _parse_junit_root(text)
        if root is None:
            failures += 1
            continue
        failures += _unfinished_files(root)
        reports_parsed += 1
        observations.extend(parse_junit_xml(text, run_id=run_id))

    return CollectionResult(
        observations=tuple(observations),
        reports_parsed=reports_parsed,
        failures=failures,
    )
