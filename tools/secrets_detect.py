#!/usr/bin/env python3
"""
Secrets Detect Tool - Scan for hardcoded secrets

Scans files and directories for hardcoded secrets like API keys, passwords, and private keys.
"""

import fnmatch
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ScanOutcome:
    """Outcome of one file scan: clean/findings are distinct from skipped or failed reads."""
    findings: list[dict[str, str]]
    status: str  # "scanned" | "skipped" | "error"
    reason: str = ""
    error: str = ""

    @property
    def inspected(self) -> bool:
        return self.status == "scanned"


def _host_backend_error(task_id: Optional[str]) -> Optional[str]:
    """Refuse host-only directory/file reads when the task uses a non-local terminal backend."""
    task = task_id or "default"
    hosted = False
    backend = "local"
    try:
        from terminal_backends.hosted_scope import hosted_scope
        from terminal_backends.workspace_paths import _terminal_env_type_for_task

        hosted = hosted_scope() is not None
        backend = str(_terminal_env_type_for_task(task) or "local").lower()
    except Exception:
        backend = (os.environ.get("TERMINAL_ENV") or "local").lower()
    env_backend = (os.environ.get("TERMINAL_ENV") or "").strip().lower()
    if backend == "local" and env_backend and env_backend != "local":
        backend = env_backend
    if not hosted and backend == "local":
        return None
    label = "hosted sandbox" if hosted and backend == "local" else backend
    return (
        f"secrets_detect reads files on the local host filesystem, but this task uses "
        f"terminal backend '{label}'. Run it in a local-backend session instead."
    )


SECRET_PATTERNS = [
    (r"(?i)(api[_-]?key|apikey)\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{20,})['\"]?", "API Key", "high"),
    (r"(?i)(secret[_-]?key|secretkey)\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{16,})['\"]?", "Secret Key", "high"),
    (r"(?i)(password|passwd|pwd)\s*[=:]\s*['\"]?([^\s'\"]{8,})['\"]?", "Password", "high"),
    (r"(?i)(access[_-]?token|access_token|auth[_-]?token)\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{16,})['\"]?", "Access Token", "high"),
    (r"(?i)aws[_-]?access[_-]?key[_-]?id\s*[=:]\s*['\"]?([A-Z0-9]{20})['\"]?", "AWS Access Key", "critical"),
    (r"(?i)aws[_-]?secret[_-]?access[_-]?key\s*[=:]\s*['\"]?([A-Za-z0-9/+=]{40})['\"]?", "AWS Secret Key", "critical"),
    (r"(?i)bearer\s+[A-Za-z0-9_\-\.]+", "Bearer Token", "high"),
    (r"(?i)token\s*[=:]\s*['\"]?([A-Za-z0-9_\-\.]{16,})['\"]?", "Generic Token", "medium"),
    (r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----", "Private Key", "critical"),
    (r"-----BEGIN CERTIFICATE-----", "Certificate", "medium"),
    (r"(?i)(client[_-]?secret|clientsecret)\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{16,})['\"]?", "Client Secret", "high"),
    (r"(?i)(private[_-]?key|privatekey)\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{16,})['\"]?", "Private Key", "high"),
    (r"github[_-]?token\s*[=:]\s*['\"]?([A-Za-z0-9_]{36,})['\"]?", "GitHub Token", "high"),
    (r"(?i)slack[_-]?(token|bearer)\s*[=:]\s*['\"]?(xox[baprs]-[^\s'\"]{10,})['\"]?", "Slack Token", "high"),
    (r"(?i)stripe[_-]?(sk|secret)[_-]?(key)?\s*[=:]\s*['\"]?([sr]k_(?:live|test)_[A-Za-z0-9]{24,})['\"]?", "Stripe Key", "critical"),
]

EXCLUDE_PATTERNS = [
    r"\.(test|spec)\.py$",
    r"node_modules/",
    r"\.git/",
    r"__pycache__/",
    r"\.min\.js$",
    r"\.map$",
    r"package-lock\.json$",
    r"package\.json$",
    r"requirements\.txt$",
    r"\.env\.example$",
    r"\.gitignore$",
]


def _should_exclude(file_path: str) -> bool:
    """Check if file should be excluded from scanning."""
    for pattern in EXCLUDE_PATTERNS:
        if re.search(pattern, file_path):
            return True
    return False


def _compile_exclude_patterns(patterns: Optional[list[str]]) -> list[re.Pattern]:
    """Compile user ``exclude_patterns`` safely.

    Each entry is tried as a regex first; when that fails (e.g. the documented glob
    ``*.test.py`` raises ``nothing to repeat``) it is translated as an fnmatch glob so
    documented glob examples work instead of crashing the scan. Unusable entries are
    logged and skipped rather than raising.
    """
    compiled: list[re.Pattern] = []
    for pat in patterns or []:
        if not isinstance(pat, str) or not pat:
            continue
        try:
            compiled.append(re.compile(pat))
        except re.error:
            try:
                compiled.append(re.compile(fnmatch.translate(pat)))
            except re.error as exc:  # pragma: no cover - fnmatch.translate rarely fails
                logger.warning("secrets_detect: ignoring invalid exclude pattern %r: %s", pat, exc)
    return compiled


def _is_excluded_by_custom(file_path: str, exclude_compiled: Optional[list[re.Pattern]]) -> bool:
    return any(rx.search(file_path) for rx in (exclude_compiled or []))


def _secret_span(match: "re.Match") -> tuple:
    """Return the (start, end) span of the credential value inside *match*.

    Patterns are written as ``(label group(s)) ... (value group)``: the last non-empty
    capturing group is the secret value (so the variable/key label stays readable in
    context). Patterns without groups (bearer token, private-key header, certificate)
    mask the whole match.
    """
    if match.lastindex:
        for idx in range(match.lastindex, 0, -1):
            start, end = match.span(idx)
            if start >= 0 and end > start:
                return start, end
    return match.start(), match.end()


def _scan_file(file_path: str, custom_patterns: Optional[list[tuple]] = None) -> ScanOutcome:
    """Scan a single file for secrets and report an explicit outcome.

    Every detected credential span in the file is masked BEFORE any context is built,
    so neither the matched credential (not even a prefix) nor a nearby/adjacent secret
    can leak into the serialized result. Clean files are ``scanned`` with no findings;
    oversized/unreadable files are ``skipped``/``error`` so callers can report incomplete
    coverage instead of counting them as inspected.
    """
    try:
        if not os.path.isfile(file_path):
            return ScanOutcome([], "skipped", reason="not_file")
        if os.path.getsize(file_path) > 10 * 1024 * 1024:
            return ScanOutcome([], "skipped", reason="too_large")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except OSError as exc:
        return ScanOutcome([], "error", reason="unreadable", error=str(exc))
    except Exception as exc:
        return ScanOutcome([], "error", reason="read_failed", error=str(exc))

    findings = []
    all_patterns = list(SECRET_PATTERNS)
    if custom_patterns:
        all_patterns.extend(custom_patterns)

    raw_matches = []
    for pattern, secret_type, severity in all_patterns:
        try:
            matches = re.finditer(pattern, content, re.MULTILINE)
        except re.error:
            continue
        for match in matches:
            if match.end() <= match.start():
                continue
            sec_start, sec_end = _secret_span(match)
            raw_matches.append({
                "sec_start": sec_start,
                "sec_end": sec_end,
                "full_start": match.start(),
                "full_end": match.end(),
                "type": secret_type,
                "severity": severity,
            })

    # Mask EVERY detected secret span in a same-length copy of the content. Using
    # same-length replacement keeps original offsets valid for line/context slicing.
    masked_chars = list(content)
    for item in raw_matches:
        for i in range(item["sec_start"], item["sec_end"]):
            masked_chars[i] = "*"
    masked_content = "".join(masked_chars)

    for item in raw_matches:
        line_num = content[:item["full_start"]].count("\n") + 1
        ctx_start = max(0, item["full_start"] - 30)
        ctx_end = min(len(masked_content), item["full_end"] + 30)
        context = masked_content[ctx_start:ctx_end].replace("\n", " ")

        findings.append({
            "type": item["type"],
            "severity": item["severity"],
            "file": file_path,
            "line": line_num,
            "context": context[:100],
        })

    return ScanOutcome(findings, "scanned")


MAX_FILES_LIMIT = 1000

def _scan_directory(dir_path: str, max_depth: int = 5, custom_patterns: Optional[list] = None, exclude_custom: Optional[list[Any]] = None) -> tuple:
    """Scan a directory for secrets.

    Returns:
        (findings, files_scanned, skipped, errors) — findings; number of files actually
        inspected; and explicit records for files skipped or unreadable.
    """
    findings = []
    files_scanned = 0
    skipped: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    if exclude_custom and all(hasattr(p, "search") for p in exclude_custom):
        exclude_compiled = list(exclude_custom)
    else:
        exclude_compiled = _compile_exclude_patterns(exclude_custom)
    
    for root, dirs, files in os.walk(dir_path):
        depth = root[len(dir_path):].count(os.sep)
        if depth > max_depth:
            continue
        
        if files_scanned >= MAX_FILES_LIMIT:
            break
        
        dirs[:] = [d for d in dirs if not _should_exclude(os.path.join(root, d))]
        
        for file in files:
            if files_scanned >= MAX_FILES_LIMIT:
                break
                
            file_path = os.path.join(root, file)
            
            if _is_excluded_by_custom(file_path, exclude_compiled):
                continue
            
            if not _should_exclude(file_path):
                outcome = _scan_file(file_path, custom_patterns=custom_patterns)
                if outcome.status == "scanned":
                    files_scanned += 1
                    findings.extend(outcome.findings)
                elif outcome.status == "skipped":
                    skipped.append({"file": file_path, "reason": outcome.reason})
                else:
                    errors.append({"file": file_path, "error": outcome.error or outcome.reason})
    
    return findings, files_scanned, skipped, errors


def secrets_detect(
    path: str,
    patterns: Optional[list[str]] = None,
    exclude_patterns: Optional[list[str]] = None,
    severity: str = "all",
    task_id: Optional[str] = None,
) -> str:
    """
    Scan files for hardcoded secrets like API keys, passwords, and private keys.

    Args:
        path: Path to scan (file or directory)
        patterns: Custom regex patterns to detect (optional)
        exclude_patterns: Patterns to exclude (e.g., *.test.py)
        severity: Filter by severity: critical, high, medium, low, all
        task_id: Optional task ID for tracking

    Returns:
        JSON string with scan results
    """
    backend_error = _host_backend_error(task_id)
    if backend_error:
        return json.dumps({"success": False, "error": backend_error}, ensure_ascii=False)

    if not os.path.exists(path):
        return json.dumps({
            "success": False,
            "error": f"Path not found: {path}",
        })
    
    if not os.path.isfile(path) and not os.path.isdir(path):
        return json.dumps({
            "success": False,
            "error": f"Invalid path: {path}",
        })
    
    abs_path = os.path.abspath(path)
    if not abs_path:
        return json.dumps({
            "success": False,
            "error": "Invalid path resolution",
        })
    
    if not os.path.isfile(path) and os.path.isdir(path):
        if not os.access(path, os.R_OK):
            return json.dumps({
                "success": False,
                "error": f"Directory not readable: {path}",
            })
    
    custom_patterns = []
    if patterns:
        for p in patterns:
            try:
                re.compile(p)
                custom_patterns.append((p, "Custom Pattern", "high"))
            except re.error:
                logger.warning("secrets_detect: ignoring invalid custom pattern %r", p)

    # Compile/validate exclude patterns once: regex first, fnmatch glob fallback so the
    # documented example '*.test.py' works and malformed regexes never crash the scan.
    exclude_compiled = _compile_exclude_patterns(exclude_patterns)
    
    all_findings = []
    files_scanned = 0
    skipped: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    
    if os.path.isfile(path):
        excluded = _is_excluded_by_custom(path, exclude_compiled)
        if not excluded and not _should_exclude(path):
            outcome = _scan_file(path, custom_patterns=custom_patterns)
            if outcome.status == "scanned":
                all_findings = outcome.findings
                files_scanned = 1
            elif outcome.status == "skipped":
                skipped.append({"file": path, "reason": outcome.reason})
            else:
                errors.append({"file": path, "error": outcome.error or outcome.reason})
    else:
        all_findings, files_scanned, skipped, errors = _scan_directory(
            path, custom_patterns=custom_patterns, exclude_custom=exclude_compiled
        )
    
    severity_filter = severity.upper() if severity != "all" else "ALL"
    if severity_filter != "ALL":
        all_findings = [f for f in all_findings if f["severity"].upper() == severity_filter]
    
    critical = [f for f in all_findings if f["severity"] == "critical"]
    high = [f for f in all_findings if f["severity"] == "high"]
    medium = [f for f in all_findings if f["severity"] == "medium"]
    low = [f for f in all_findings if f["severity"] == "low"]
    incomplete = bool(skipped or errors)
    if all_findings:
        recommendation = "Review and remove any hardcoded secrets. Use environment variables or secret management tools instead."
    elif incomplete:
        recommendation = "No secrets detected in scanned files, but some files could not be scanned; coverage is incomplete."
    else:
        recommendation = "No secrets detected."
    
    result = {
        "success": True,
        "path": path,
        "total_findings": len(all_findings),
        "findings": all_findings[:100],
        "skipped": skipped[:100],
        "errors": errors[:100],
        "summary": {
            "critical": len(critical),
            "high": len(high),
            "medium": len(medium),
            "low": len(low),
            "files_scanned": files_scanned,
            "files_skipped": len(skipped),
            "files_failed": len(errors),
            "scan_incomplete": incomplete,
        },
        "recommendation": recommendation,
    }
    
    return json.dumps(result, ensure_ascii=False)


def check_secrets_detect_requirements() -> bool:
    """Secrets detect tool has no external requirements."""
    return True


SECRETS_DETECT_SCHEMA = {
    "name": "secrets_detect",
    "description": (
        "Scan files for hardcoded secrets like API keys, passwords, and private keys.\n\n"
        "Parameters:\n"
        "- path: Path to scan (file or directory)\n"
        "- patterns: Custom regex patterns to detect\n"
        "- exclude_patterns: Patterns to exclude\n"
        "- severity: Filter by severity: critical, high, medium, low, all"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to scan (file or directory)",
            },
            "patterns": {
                "type": "array",
                "description": "Custom regex patterns to detect",
                "items": {"type": "string"},
            },
            "exclude_patterns": {
                "type": "array",
                "description": "Patterns to exclude (e.g., *.test.py)",
                "items": {"type": "string"},
            },
            "severity": {
                "type": "string",
                "description": "Filter by severity: critical, high, medium, low, all",
                "enum": ["critical", "high", "medium", "low", "all"],
                "default": "all",
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
        "required": ["path"],
    },
}


from tools.registry import registry

registry.register(
    name="secrets_detect",
    toolset="security",
    schema=SECRETS_DETECT_SCHEMA,
    handler=lambda args, **kw: secrets_detect(
        path=args.get("path", ""),
        patterns=args.get("patterns"),
        exclude_patterns=args.get("exclude_patterns"),
        severity=args.get("severity", "all"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_secrets_detect_requirements,
    emoji="🔐",
)