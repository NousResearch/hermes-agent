"""Collect and merge per-subprocess pytest JUnit XML reports with retry-flake markers.

Used by ``scripts/run_tests_parallel.py`` and ``scripts/run_tests_pooled.py`` only when
``--junit-xml`` / ``HERMES_TEST_JUNIT_XML`` is set. When unset, nothing here runs.

Stdlib only (``xml.etree.ElementTree``).
"""

from __future__ import annotations

import copy
import threading
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

_FORBIDDEN_XML_TOKENS = ("<!DOCTYPE", "<!ENTITY")


def _case_key(elem: ET.Element) -> tuple[str, str]:
    return (elem.attrib.get("classname", ""), elem.attrib.get("name", ""))


def _failed_message(elem: ET.Element) -> tuple[str, str] | None:
    for tag in ("failure", "error"):
        child = elem.find(tag)
        if child is not None:
            return child.attrib.get("message", "failed on attempt 1"), (child.text or "")
    return None


def _attempt_failures(elem: ET.Element, attempt_idx: int) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for tag in ("failure", "error", "flakyFailure", "flakyError"):
        for child in elem.findall(tag):
            msg = child.attrib.get("message") or f"failed on attempt {attempt_idx}"
            found.append((msg, child.text or ""))
    return found


def _case_matches_file(elem: ET.Element, rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    file_attr = elem.attrib.get("file", "").replace("\\", "/")
    if file_attr:
        return file_attr == norm
    mod_prefix = norm.removesuffix(".py").replace("/", ".")
    classname = elem.attrib.get("classname", "")
    return classname == mod_prefix or classname.startswith(mod_prefix + ".")


def filter_junit_xml_for_files(
    xml_text: str,
    rel_paths: set[str],
    *,
    invert: bool = False,
) -> str:
    """Return JUnit XML keeping (or excluding when ``invert=True``) cases for ``rel_paths``."""
    cases = parse_junit_cases(xml_text)
    if not cases:
        return ""
    kept = [
        elem
        for elem in cases
        if any(_case_matches_file(elem, rel) for rel in rel_paths) is (not invert)
    ]
    if not kept:
        return ""
    suite = ET.Element("testsuite", {"tests": str(len(kept))})
    for elem in kept:
        suite.append(elem)
    return ET.tostring(suite, encoding="unicode")


def parse_junit_cases(xml_text: str, *, default_file: str = "") -> list[ET.Element]:
    """Extract ``<testcase>`` elements from one pytest JUnit XML document."""
    if not xml_text.strip():
        return []
    upper = xml_text.upper()
    if any(token in upper for token in _FORBIDDEN_XML_TOKENS):
        return []
    try:
        root = ET.fromstring(xml_text)  # noqa: S314 -- stdlib-only CI helper parsing our own pytest JUnit XML (DOCTYPE/ENTITY rejected above)
    except ET.ParseError:
        return []
    cases: list[ET.Element] = []
    for elem in root.iter("testcase"):
        copied = copy.deepcopy(elem)
        if default_file and "file" not in copied.attrib:
            copied.attrib["file"] = default_file
        cases.append(copied)
    return cases


def annotate_retry_flakes(
    prior_attempts_xml: str | Sequence[str],
    retry_xml: str,
    *,
    default_file: str = "",
) -> list[ET.Element]:
    """Attach ``<flakyFailure>`` to each passing case that failed a prior attempt."""
    prior_list = (
        [prior_attempts_xml] if isinstance(prior_attempts_xml, str) else list(prior_attempts_xml)
    )
    failed_by_key: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for attempt_idx, attempt_xml in enumerate(prior_list, start=1):
        for elem in parse_junit_cases(attempt_xml, default_file=default_file):
            entries = _attempt_failures(elem, attempt_idx)
            if entries:
                failed_by_key.setdefault(_case_key(elem), []).extend(entries)

    retry_cases = parse_junit_cases(retry_xml, default_file=default_file)
    for elem in retry_cases:
        entries = failed_by_key.get(_case_key(elem))
        if not entries or _failed_message(elem) is not None or elem.find("skipped") is not None:
            continue
        # One element per recorded failure: identical text from two attempts is still two failures.
        for message, detail in entries:
            flaky = ET.SubElement(elem, "flakyFailure", {"message": message})
            if detail:
                flaky.text = detail
    return retry_cases


def read_junit_file(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


class JUnitCollector:
    """Thread-safe accumulator writing one merged JUnit XML suite at the end of a run."""

    def __init__(self, suite_name: str = "pytest") -> None:
        self.suite_name = suite_name
        self._lock = threading.Lock()
        self._cases: list[ET.Element] = []

    def add_xml(self, xml_text: str, *, default_file: str = "") -> None:
        cases = parse_junit_cases(xml_text, default_file=default_file)
        if not cases:
            return
        with self._lock:
            self._cases.extend(cases)

    def add_retry_healed(
        self,
        prior_attempts_xml: str | Sequence[str],
        retry_xml: str,
        *,
        default_file: str = "",
    ) -> None:
        cases = annotate_retry_flakes(prior_attempts_xml, retry_xml, default_file=default_file)
        if not cases:
            return
        with self._lock:
            self._cases.extend(cases)

    def add_cases(self, cases: list[ET.Element]) -> None:
        if not cases:
            return
        with self._lock:
            self._cases.extend(cases)

    def snapshot_cases(self) -> list[ET.Element]:
        with self._lock:
            return list(self._cases)

    def to_xml(self) -> str:
        cases = self.snapshot_cases()
        suite = ET.Element("testsuite", {"name": self.suite_name, "tests": str(len(cases))})
        for case in cases:
            suite.append(case)
        return ET.tostring(suite, encoding="unicode")

    def write(self, dest: Path, *, unfinished: int = 0) -> int:
        """Write merged ``<testsuites><testsuite>...</testsuite></testsuites>`` and return count.

        *unfinished* files ended before reporting all their tests; the flake watchdog counts them as missing.
        """
        with self._lock:
            cases = list(self._cases)
        failures = sum(1 for c in cases if c.find("failure") is not None)
        errors = sum(1 for c in cases if c.find("error") is not None)
        skipped = sum(1 for c in cases if c.find("skipped") is not None)
        total_time = sum(float(c.attrib.get("time", 0.0) or 0.0) for c in cases)

        root = ET.Element("testsuites", {"unfinished": str(unfinished)})
        suite = ET.SubElement(
            root,
            "testsuite",
            {
                "name": self.suite_name,
                "tests": str(len(cases)),
                "failures": str(failures),
                "errors": str(errors),
                "skipped": str(skipped),
                "time": f"{total_time:.3f}",
            },
        )
        for case in cases:
            suite.append(case)

        dest.parent.mkdir(parents=True, exist_ok=True)
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(dest, encoding="utf-8", xml_declaration=True)
        return len(cases)
