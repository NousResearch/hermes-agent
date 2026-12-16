"""Task Discovery Engine - discovers tasks from multiple sources."""

import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from autoschedule.config.schema import ProjectConfig, load_autoschedule_config
from autoschedule.models import Task, TaskSource, TaskType, TaskStatus

logger = logging.getLogger(__name__)

# Compiled per pattern-set, not per call: _discover_todo_comments runs once per
# project per cycle and re-compiled an identical regex every time.
_COMMENT_REGEX_CACHE: dict[tuple[str, ...], re.Pattern[str]] = {}


@dataclass
class TaskDiscoveryConfig:
    """Configuration for task discovery."""

    scan_todo_comments: bool = True
    scan_planning_files: bool = True
    scan_git: bool = True
    scan_diagnostics: bool = True
    todo_patterns: list[str] = field(
        default_factory=lambda: [
            r"TODO",
            r"FIXME",
            r"BUG",
            r"HACK",
            r"XXX",
            r"MISSING",
            r"NOT_IMPLEMENTED",
            r"PLACEHOLDER",
        ]
    )
    planning_files: list[str] = field(
        default_factory=lambda: [
            "TODO.md",
            "TASKS.md",
            "ROADMAP.md",
            "PLAN.md",
            "PROJECT_PLAN.md",
            "CHANGELOG.md",
            "BACKLOG.md",
        ]
    )
    max_tasks_per_project: int = 100


class TaskDiscoveryEngine:
    """Discovers tasks from multiple sources within a project."""

    def __init__(self, config: Optional[TaskDiscoveryConfig] = None):
        self.config = config or TaskDiscoveryConfig()

    def discover_tasks(self, project) -> list[Task]:
        """Discover all tasks for a project."""
        all_tasks = []

        if self.config.scan_todo_comments:
            all_tasks.extend(self._discover_todo_comments(project))

        if self.config.scan_planning_files:
            all_tasks.extend(self._discover_planning_files(project))

        if self.config.scan_git:
            all_tasks.extend(self._discover_git_tasks(project))

        if self.config.scan_diagnostics:
            all_tasks.extend(self._discover_diagnostic_tasks(project))

        # Limit tasks per project
        if len(all_tasks) > self.config.max_tasks_per_project:
            logger.warning(
                f"Project {project.name} has {len(all_tasks)} tasks, limiting to {self.config.max_tasks_per_project}"
            )
            all_tasks = all_tasks[: self.config.max_tasks_per_project]

        logger.info(f"Discovered {len(all_tasks)} tasks for project {project.name}")
        return all_tasks

    def _discover_todo_comments(self, project) -> list[Task]:
        """Discover tasks from TODO/FIXME/etc comments in source code."""
        tasks = []
        root_path = Path(project.root_path)

        # Build regex pattern for TODO-like comments
        patterns = self.config.todo_patterns
        # NOTE on the shape: this is an f-string and the comment-prefix branch needs
        # doubled braces — a single {1,2} parses as a replacement field, which shifts
        # the capture groups (keyword becomes group(2)) and raises inside the match
        # loop below, swallowed per-file: zero TODO/FIXME comments ever discovered.
        pattern_key = tuple(patterns)
        comment_regex = _COMMENT_REGEX_CACHE.get(pattern_key)
        if comment_regex is None:
            pattern_regex = r"|".join(patterns)
            comment_regex = re.compile(
                rf"(?://|#|/\*|\*{{1,2}}\s|--|;|%)\s*({pattern_regex})[:\s]*(.+)",
                re.IGNORECASE,
            )
            _COMMENT_REGEX_CACHE[pattern_key] = comment_regex

        excluded_dirs = project.config.get("excluded_dirs", [])
        max_size = project.config.get("file_size_limit_mb", 10) * 1024 * 1024

        for file_path in self._iter_source_files(root_path, excluded_dirs, max_size):
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                matches = comment_regex.finditer(content)

                for match in matches:
                    keyword = match.group(1).upper()
                    description = match.group(2).strip()

                    # Skip if description is too short or looks like noise
                    if len(description) < 3:
                        continue

                    # Determine task type from keyword
                    task_type = self._keyword_to_task_type(keyword)

                    # Get line number
                    line_no = content[: match.start()].count("\n") + 1

                    task = Task.create(
                        project_id=project.project_id,
                        title=f"{keyword}: {description[:80]}",
                        description=f"Found in {file_path.relative_to(root_path)}:{line_no}\n\n{description}",
                        source=TaskSource.TODO_COMMENT,
                        source_reference=f"{file_path.relative_to(root_path)}:{line_no}",
                        task_type=task_type,
                        priority=self._estimate_priority_from_keyword(keyword),
                        complexity=self._estimate_complexity(description),
                        estimated_duration_minutes=self._estimate_duration(
                            description, task_type
                        ),
                        metadata={
                            "file": str(file_path.relative_to(root_path)),
                            "line": line_no,
                            "keyword": keyword,
                        },
                    )
                    tasks.append(task)

            except OSError as e:
                logger.debug(f"Failed to scan {file_path}: {e}")

        return tasks

    def _discover_planning_files(self, project) -> list[Task]:
        """Discover tasks from planning documents."""
        tasks = []
        root_path = Path(project.root_path)

        for plan_file in self.config.planning_files:
            file_path = root_path / plan_file
            if not file_path.exists():
                continue

            try:
                content = file_path.read_text(encoding="utf-8")
                tasks.extend(self._parse_planning_file(project, file_path, content))
            except OSError as e:
                logger.debug(f"Failed to parse planning file {file_path}: {e}")

        return tasks

    def _parse_planning_file(
        self, project, file_path: Path, content: str
    ) -> list[Task]:
        """Parse a planning file for tasks."""
        tasks = []

        # Markdown task list pattern: - [ ] Task description.
        # The whitespace runs are HORIZONTAL-only ([^\S\n]*): a bare \s*
        # crosses newlines, which let an EMPTY checkbox steal the next line's
        # description (the same task discovered twice) and shifted every
        # line-number after a blank line by one.
        task_pattern = re.compile(
            r"^[^\S\n]*[-*+][^\S\n]*\[([ xX])\][^\S\n]*(.+)$", re.MULTILINE
        )

        for match in task_pattern.finditer(content):
            status_char = match.group(1)
            description = match.group(2).strip()

            if not description:
                continue

            is_done = status_char.lower() == "x"
            line_no = content[: match.start()].count("\n") + 1

            task = Task.create(
                project_id=project.project_id,
                title=description[:100],
                description=f"From {file_path.name}:{line_no}\n\n{description}",
                source=TaskSource.PLANNING_FILE,
                source_reference=f"{file_path.name}:{line_no}",
                task_type=self._infer_task_type(description),
                status=TaskStatus.COMPLETED if is_done else TaskStatus.PENDING,
                priority=self._estimate_priority_from_text(description),
                complexity=self._estimate_complexity(description),
                estimated_duration_minutes=self._estimate_duration(description),
                metadata={
                    "file": file_path.name,
                    "line": line_no,
                    "original_status": "done" if is_done else "pending",
                },
            )
            tasks.append(task)

        # Also look for numbered lists and headers that might indicate tasks
        header_pattern = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
        for match in header_pattern.finditer(content):
            header = match.group(1).strip()
            # Check if header looks like a task
            if any(
                kw in header.lower()
                for kw in ["implement", "add", "fix", "create", "build", "refactor"]
            ):
                line_no = content[: match.start()].count("\n") + 1
                task = Task.create(
                    project_id=project.project_id,
                    title=header[:100],
                    description=f"From {file_path.name}:{line_no} (header)\n\n{header}",
                    source=TaskSource.PLANNING_FILE,
                    source_reference=f"{file_path.name}:{line_no}",
                    task_type=self._infer_task_type(header),
                    priority=self._estimate_priority_from_text(header),
                    metadata={
                        "file": file_path.name,
                        "line": line_no,
                        "type": "header",
                    },
                )
                tasks.append(task)

        return tasks

    def _discover_git_tasks(self, project) -> list[Task]:
        """Discover tasks from git analysis."""
        tasks = []
        root_path = Path(project.root_path)

        try:
            # Check for uncommitted changes
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                changes = result.stdout.strip().split("\n")
                if len(changes) > 0:
                    task = Task.create(
                        project_id=project.project_id,
                        title=f"Review {len(changes)} uncommitted changes",
                        description=f"Project has {len(changes)} uncommitted files that may need review, testing, or completion.",
                        source=TaskSource.GIT_ANALYSIS,
                        source_reference="git status",
                        task_type=TaskType.REFACTORING,
                        priority=4,
                        complexity=3,
                        estimated_duration_minutes=30,
                        metadata={"change_count": len(changes)},
                    )
                    tasks.append(task)

            # Check for stale branches
            result = subprocess.run(
                [
                    "git",
                    "branch",
                    "-a",
                    "--format=%(refname:short)|%(committerdate:iso8601)",
                ],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0:
                for line in result.stdout.strip().split("\n"):
                    if "|" in line:
                        branch, _date_str = line.split("|", 1)
                        if (
                            not branch.startswith("origin/HEAD")
                            and "HEAD" not in branch
                        ):
                            # Could analyze branch age here
                            pass

            # Check for recent commits that might need follow-up
            result = subprocess.run(
                ["git", "log", "--oneline", "-20", "--grep=TODO\\|FIXME\\|WIP\\|HACK"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                for line in result.stdout.strip().split("\n"):
                    parts = line.split(" ", 1)
                    if len(parts) == 2:
                        commit_hash, message = parts
                        task = Task.create(
                            project_id=project.project_id,
                            title=f"Follow up on commit: {message[:80]}",
                            description=f"Commit {commit_hash} contains TODO/FIXME/WIP marker: {message}",
                            source=TaskSource.GIT_ANALYSIS,
                            source_reference=f"git log {commit_hash}",
                            task_type=TaskType.TECH_DEBT,
                            priority=5,
                            complexity=4,
                            estimated_duration_minutes=45,
                            metadata={"commit_hash": commit_hash},
                        )
                        tasks.append(task)

        except (subprocess.CalledProcessError, OSError, UnicodeDecodeError) as e:
            logger.debug(f"Git analysis failed for {project.name}: {e}")

        return tasks

    def _discover_diagnostic_tasks(self, project) -> list[Task]:
        """Discover tasks from diagnostic tools (tests, lint, typecheck, build)."""
        tasks = []
        root_path = Path(project.root_path)

        # Check for package.json and run npm test/lint/typecheck
        if (root_path / "package.json").exists():
            tasks.extend(self._check_npm_diagnostics(project, root_path))

        # Check for Python project
        if any(
            (root_path / f).exists()
            for f in ["pyproject.toml", "requirements.txt", "setup.py"]
        ):
            tasks.extend(self._check_python_diagnostics(project, root_path))

        # Check for Rust project
        if (root_path / "Cargo.toml").exists():
            tasks.extend(self._check_rust_diagnostics(project, root_path))

        # Check for Go project
        if (root_path / "go.mod").exists():
            tasks.extend(self._check_go_diagnostics(project, root_path))

        return tasks

    def _check_npm_diagnostics(self, project, root_path: Path) -> list[Task]:
        """Check npm/yarn/pnpm diagnostics."""
        tasks = []

        try:
            # Read package.json for scripts
            import json

            pkg = json.loads((root_path / "package.json").read_text())
            scripts = pkg.get("scripts", {})

            # Check for test script
            if "test" in scripts:
                result = subprocess.run(
                    ["npm", "test", "--", "--passWithNoTests"],
                    cwd=root_path,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if result.returncode != 0:
                    tasks.append(
                        Task.create(
                            project_id=project.project_id,
                            title="Fix failing tests",
                            description=f"npm test failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                            source=TaskSource.DIAGNOSTICS,
                            source_reference="npm test",
                            task_type=TaskType.TESTING,
                            priority=8,
                            complexity=5,
                            estimated_duration_minutes=60,
                            verification_requirements=["unit-tests"],
                        )
                    )

            # Check for lint script
            if "lint" in scripts:
                result = subprocess.run(
                    ["npm", "run", "lint"],
                    cwd=root_path,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if result.returncode != 0:
                    tasks.append(
                        Task.create(
                            project_id=project.project_id,
                            title="Fix linting errors",
                            description=f"npm run lint failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                            source=TaskSource.DIAGNOSTICS,
                            source_reference="npm run lint",
                            task_type=TaskType.TECH_DEBT,
                            priority=6,
                            complexity=3,
                            estimated_duration_minutes=30,
                            verification_requirements=["lint"],
                        )
                    )

            # Check for typecheck script
            if "typecheck" in scripts or "tsc" in scripts:
                script = "typecheck" if "typecheck" in scripts else "tsc"
                result = subprocess.run(
                    ["npm", "run", script],
                    cwd=root_path,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if result.returncode != 0:
                    tasks.append(
                        Task.create(
                            project_id=project.project_id,
                            title="Fix TypeScript type errors",
                            description=f"npm run {script} failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                            source=TaskSource.DIAGNOSTICS,
                            source_reference=f"npm run {script}",
                            task_type=TaskType.TECH_DEBT,
                            priority=7,
                            complexity=4,
                            estimated_duration_minutes=45,
                            verification_requirements=["typecheck"],
                        )
                    )

            # Check for build script
            if "build" in scripts:
                result = subprocess.run(
                    ["npm", "run", "build"],
                    cwd=root_path,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if result.returncode != 0:
                    tasks.append(
                        Task.create(
                            project_id=project.project_id,
                            title="Fix build failure",
                            description=f"npm run build failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                            source=TaskSource.DIAGNOSTICS,
                            source_reference="npm run build",
                            task_type=TaskType.TECH_DEBT,
                            priority=9,
                            complexity=5,
                            estimated_duration_minutes=60,
                            verification_requirements=["build"],
                        )
                    )

        except subprocess.TimeoutExpired:
            logger.debug(f"npm diagnostics timed out for {project.name}")
        except (subprocess.CalledProcessError, OSError, json.JSONDecodeError) as e:
            logger.debug(f"npm diagnostics failed for {project.name}: {e}")

        return tasks

    def _check_python_diagnostics(self, project, root_path: Path) -> list[Task]:
        """Check Python diagnostics (pytest, mypy, ruff, etc.)."""
        tasks = []

        try:
            # Check pytest
            if (root_path / "pytest.ini").exists() or (
                root_path / "pyproject.toml"
            ).exists():
                result = subprocess.run(
                    ["python", "-m", "pytest", "--co", "-q"],
                    cwd=root_path,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if (
                    result.returncode != 0
                    and "no tests found" not in result.stdout.lower()
                ):
                    # Try running tests
                    result = subprocess.run(
                        ["python", "-m", "pytest", "-x", "-q"],
                        cwd=root_path,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    if result.returncode != 0:
                        tasks.append(
                            Task.create(
                                project_id=project.project_id,
                                title="Fix failing Python tests",
                                description=f"pytest failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                                source=TaskSource.DIAGNOSTICS,
                                source_reference="pytest",
                                task_type=TaskType.TESTING,
                                priority=8,
                                complexity=5,
                                estimated_duration_minutes=60,
                                verification_requirements=["unit-tests"],
                            )
                        )

            # Check mypy
            result = subprocess.run(
                ["python", "-m", "mypy", "."],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if result.returncode != 0 and "not installed" not in result.stderr.lower():
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix mypy type errors",
                        description=f"mypy failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="mypy",
                        task_type=TaskType.TECH_DEBT,
                        priority=7,
                        complexity=4,
                        estimated_duration_minutes=45,
                        verification_requirements=["typecheck"],
                    )
                )

            # Check ruff
            result = subprocess.run(
                ["python", "-m", "ruff", "check", "."],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if result.returncode != 0 and "not installed" not in result.stderr.lower():
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix ruff linting errors",
                        description=f"ruff check failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="ruff check",
                        task_type=TaskType.TECH_DEBT,
                        priority=6,
                        complexity=3,
                        estimated_duration_minutes=30,
                        verification_requirements=["lint"],
                    )
                )

        except subprocess.TimeoutExpired:
            logger.debug(f"Python diagnostics timed out for {project.name}")
        except (subprocess.CalledProcessError, OSError) as e:
            logger.debug(f"Python diagnostics failed for {project.name}: {e}")

        return tasks

    def _check_rust_diagnostics(self, project, root_path: Path) -> list[Task]:
        """Check Rust diagnostics (cargo check, cargo test, clippy)."""
        tasks = []

        try:
            # cargo check
            result = subprocess.run(
                ["cargo", "check"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0:
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix Rust compilation errors",
                        description=f"cargo check failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="cargo check",
                        task_type=TaskType.TECH_DEBT,
                        priority=9,
                        complexity=5,
                        estimated_duration_minutes=60,
                        verification_requirements=["build"],
                    )
                )

            # cargo test
            result = subprocess.run(
                ["cargo", "test", "--no-run"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if result.returncode == 0:
                result = subprocess.run(
                    ["cargo", "test"],
                    cwd=root_path,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                if result.returncode != 0:
                    tasks.append(
                        Task.create(
                            project_id=project.project_id,
                            title="Fix failing Rust tests",
                            description=f"cargo test failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                            source=TaskSource.DIAGNOSTICS,
                            source_reference="cargo test",
                            task_type=TaskType.TESTING,
                            priority=8,
                            complexity=5,
                            estimated_duration_minutes=60,
                            verification_requirements=["unit-tests"],
                        )
                    )

            # clippy
            result = subprocess.run(
                ["cargo", "clippy", "--", "-D", "warnings"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0:
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix clippy warnings",
                        description=f"cargo clippy failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="cargo clippy",
                        task_type=TaskType.TECH_DEBT,
                        priority=6,
                        complexity=3,
                        estimated_duration_minutes=30,
                        verification_requirements=["lint"],
                    )
                )

        except subprocess.TimeoutExpired:
            logger.debug(f"Rust diagnostics timed out for {project.name}")
        except (subprocess.CalledProcessError, OSError) as e:
            logger.debug(f"Rust diagnostics failed for {project.name}: {e}")

        return tasks

    def _check_go_diagnostics(self, project, root_path: Path) -> list[Task]:
        """Check Go diagnostics (go build, go test, go vet)."""
        tasks = []

        try:
            # go build
            result = subprocess.run(
                ["go", "build", "./..."],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0:
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix Go build errors",
                        description=f"go build failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="go build",
                        task_type=TaskType.TECH_DEBT,
                        priority=9,
                        complexity=5,
                        estimated_duration_minutes=60,
                        verification_requirements=["build"],
                    )
                )

            # go test
            result = subprocess.run(
                ["go", "test", "./..."],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if result.returncode != 0:
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix failing Go tests",
                        description=f"go test failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="go test",
                        task_type=TaskType.TESTING,
                        priority=8,
                        complexity=5,
                        estimated_duration_minutes=60,
                        verification_requirements=["unit-tests"],
                    )
                )

            # go vet
            result = subprocess.run(
                ["go", "vet", "./..."],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if result.returncode != 0:
                tasks.append(
                    Task.create(
                        project_id=project.project_id,
                        title="Fix go vet issues",
                        description=f"go vet failed:\n{result.stdout[-2000:]}\n{result.stderr[-1000:]}",
                        source=TaskSource.DIAGNOSTICS,
                        source_reference="go vet",
                        task_type=TaskType.TECH_DEBT,
                        priority=6,
                        complexity=3,
                        estimated_duration_minutes=30,
                        verification_requirements=["static-analysis"],
                    )
                )

        except (subprocess.CalledProcessError, OSError) as e:
            logger.debug(f"Go diagnostics failed for {project.name}: {e}")

        return tasks

    def _iter_source_files(
        self, root_path: Path, excluded_dirs: list[str], max_size: int
    ):
        """Iterate source files in project."""
        excluded = set(excluded_dirs)
        source_extensions = {
            ".py",
            ".js",
            ".jsx",
            ".ts",
            ".tsx",
            ".rs",
            ".go",
            ".java",
            ".kt",
            ".cs",
            ".cpp",
            ".cc",
            ".cxx",
            ".hpp",
            ".h",
            ".c",
            ".rb",
            ".php",
            ".swift",
            ".dart",
            ".scala",
            ".clj",
            ".hs",
            ".ex",
            ".exs",
            ".erl",
            ".lua",
            ".r",
            ".jl",
            ".sh",
            ".bash",
            ".vue",
            ".svelte",
            ".astro",
            ".mdx",
        }

        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [d for d in dirnames if d not in excluded]
            for filename in filenames:
                if any(filename.endswith(ext) for ext in source_extensions):
                    file_path = Path(dirpath) / filename
                    try:
                        if file_path.stat().st_size <= max_size:
                            yield file_path
                    except OSError:
                        pass

    def _keyword_to_task_type(self, keyword: str) -> TaskType:
        """Map TODO keyword to task type."""
        keyword = keyword.upper()
        if keyword in ("BUG", "FIXME"):
            return TaskType.BUG
        elif keyword in ("TODO", "MISSING", "NOT_IMPLEMENTED"):
            return TaskType.FEATURE
        elif keyword in ("HACK", "XXX"):
            return TaskType.TECH_DEBT
        elif keyword in ("PLACEHOLDER",):
            return TaskType.FEATURE
        return TaskType.UNKNOWN

    def _infer_task_type(self, text: str) -> TaskType:
        """Infer task type from text."""
        text_lower = text.lower()
        if any(w in text_lower for w in ["fix", "bug", "error", "issue", "crash"]):
            return TaskType.BUG
        elif any(
            w in text_lower
            for w in ["implement", "add", "create", "build", "new feature"]
        ):
            return TaskType.FEATURE
        elif any(
            w in text_lower
            for w in ["refactor", "cleanup", "improve", "optimize", "rewrite"]
        ):
            return TaskType.REFACTORING
        elif any(w in text_lower for w in ["test", "spec", "coverage"]):
            return TaskType.TESTING
        elif any(w in text_lower for w in ["doc", "readme", "document"]):
            return TaskType.DOCUMENTATION
        elif any(w in text_lower for w in ["security", "auth", "vulnerab", "cve"]):
            return TaskType.SECURITY
        elif any(
            w in text_lower for w in ["deploy", "release", "ci", "cd", "pipeline"]
        ):
            return TaskType.DEPLOYMENT
        elif any(
            w in text_lower for w in ["research", "investigate", "explore", "analyze"]
        ):
            return TaskType.RESEARCH
        return TaskType.UNKNOWN

    def _estimate_priority_from_keyword(self, keyword: str) -> int:
        """Estimate priority from TODO keyword."""
        keyword = keyword.upper()
        if keyword in ("BUG", "FIXME"):
            return 8
        elif keyword in ("TODO", "MISSING", "NOT_IMPLEMENTED"):
            return 6
        elif keyword in ("HACK", "XXX"):
            return 5
        elif keyword in ("PLACEHOLDER",):
            return 4
        return 5

    def _estimate_priority_from_text(self, text: str) -> int:
        """Estimate priority from task text."""
        text_lower = text.lower()
        # High priority indicators
        if any(
            w in text_lower
            for w in [
                "critical",
                "urgent",
                "security",
                "crash",
                "data loss",
                "production",
            ]
        ):
            return 9
        if any(
            w in text_lower for w in ["block", "blocker", "broken", "fail", "error"]
        ):
            return 7
        # Medium priority
        if any(
            w in text_lower
            for w in ["implement", "add", "feature", "refactor", "improve"]
        ):
            return 5
        # Low priority
        if any(
            w in text_lower for w in ["doc", "comment", "cleanup", "style", "format"]
        ):
            return 3
        return 5

    def _estimate_complexity(self, text: str) -> int:
        """Estimate task complexity from description."""
        text_lower = text.lower()
        # Simple tasks
        if any(
            w in text_lower
            for w in [
                "typo",
                "comment",
                "format",
                "rename",
                "add comment",
                "update doc",
            ]
        ):
            return 2
        # Medium tasks
        if any(
            w in text_lower
            for w in ["implement", "add", "create", "fix", "update", "modify"]
        ):
            return 5
        # Complex tasks
        if any(
            w in text_lower
            for w in [
                "refactor",
                "rewrite",
                "architecture",
                "design",
                "integrate",
                "migrate",
            ]
        ):
            return 8
        # Very complex
        if any(
            w in text_lower
            for w in ["redesign", "rearchitecture", "platform", "framework"]
        ):
            return 9
        return 5

    def _estimate_duration(
        self, text: str, task_type: TaskType = TaskType.UNKNOWN
    ) -> int:
        """Estimate task duration in minutes."""
        complexity = self._estimate_complexity(text)

        base_minutes = {
            TaskType.BUG: 60,
            TaskType.FEATURE: 120,
            TaskType.TECH_DEBT: 90,
            TaskType.REFACTORING: 120,
            TaskType.TESTING: 60,
            TaskType.DOCUMENTATION: 30,
            TaskType.SECURITY: 120,
            TaskType.DEPLOYMENT: 60,
            TaskType.RESEARCH: 90,
        }.get(task_type, 60)

        # Adjust by complexity
        multiplier = {
            1: 0.25,
            2: 0.5,
            3: 0.75,
            4: 0.9,
            5: 1.0,
            6: 1.25,
            7: 1.5,
            8: 2.0,
            9: 3.0,
        }.get(complexity, 1.0)
        return int(base_minutes * multiplier)


# Need to import os for _iter_source_files
import os
