"""Project Discovery Engine - discovers and profiles projects."""

import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from autoschedule.config.schema import ProjectConfig, load_autoschedule_config
from autoschedule.models import Project, ProjectHealth

logger = logging.getLogger(__name__)


@dataclass
class ScanResult:
    """Result of a project scan."""

    project: Project
    files_scanned: int = 0
    tasks_found: int = 0
    errors: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0


@dataclass
class ProjectDiscoveryConfig:
    """Configuration for project discovery."""

    scan_interval_minutes: int = 15
    max_projects: int = 50
    max_scan_depth: int = 10
    max_file_size_mb: int = 10
    excluded_dirs: list[str] = field(
        default_factory=lambda: [
            "node_modules",
            ".git",
            "vendor",
            "dist",
            "build",
            ".next",
            ".venv",
            "virtualenv",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "cache",
            "target",
        ]
    )
    excluded_files: list[str] = field(
        default_factory=lambda: ["*.min.js", "*.map", "*.lock", "*.log"]
    )
    git_aware: bool = True
    change_detection: bool = True
    cache_scans: bool = True


class ProjectDiscoveryEngine:
    """Discovers and profiles projects from configured directories."""

    def __init__(self, config: Optional[ProjectDiscoveryConfig] = None):
        self.config = config or ProjectDiscoveryConfig()
        self._scan_cache: dict[str, tuple[float, Project]] = {}
        self._file_hashes: dict[str, str] = {}

    def discover_projects(self, force_refresh: bool = False) -> list[Project]:
        """Discover all projects from configuration."""
        autoschedule_config = load_autoschedule_config()
        projects = []

        for project_config in autoschedule_config.projects:
            if not project_config.enabled:
                continue

            project = self._discover_project(project_config, force_refresh)
            if project:
                projects.append(project)

        logger.info(f"Discovered {len(projects)} projects")
        return projects

    def _discover_project(
        self, config: ProjectConfig, force_refresh: bool = False
    ) -> Optional[Project]:
        """Discover a single project."""
        root_path = Path(config.path).expanduser().resolve()

        if not root_path.exists():
            logger.warning(f"Project path does not exist: {root_path}")
            return None

        # Check cache
        # Monotonic for the cache window AND the stamp that feeds it: the
        # difference below decides whether a CACHED profile is served or a full
        # scan runs, so both operands must come from the same monotonic family.
        # With `time.time()` an NTP step backwards made the difference negative,
        # which served a STALE project profile as fresh — the scheduler then
        # planned against metadata that had already left the cache window.
        cache_key = str(root_path)
        if (
            not force_refresh
            and self.config.cache_scans
            and cache_key in self._scan_cache
        ):
            cached_time, cached_project = self._scan_cache[cache_key]
            if time.monotonic() - cached_time < self.config.scan_interval_minutes * 60:
                return cached_project

        # The scan duration is measured (logged), so monotonic too. The pair
        # above and this one are the same method's clock family; mixing a wall
        # start with a monotonic end is worse than either choice alone.
        start_time = time.monotonic()
        project = self._scan_project(config)
        duration = time.monotonic() - start_time

        if project:
            project.last_scan = datetime.now()
            if self.config.cache_scans:
                self._scan_cache[cache_key] = (time.monotonic(), project)
            logger.debug(f"Scanned project {project.name} in {duration:.2f}s")

        return project

    def _scan_project(self, config: ProjectConfig) -> Optional[Project]:
        """Scan a project directory and build profile."""
        root_path = Path(config.path).expanduser().resolve()

        # Detect project name
        name = self._detect_project_name(root_path)

        # Detect repository type
        repository = self._detect_repository(root_path)

        # Detect languages and frameworks
        languages, frameworks = self._detect_languages_frameworks(root_path, config)

        # Detect capabilities
        capabilities = self._detect_capabilities(root_path, languages, frameworks)

        # Detect project health
        health = self._detect_health(root_path)

        # Get git metadata
        git_metadata = self._get_git_metadata(root_path) if config.git_aware else {}

        project = Project(
            project_id=f"project_{root_path.name}_{abs(hash(str(root_path))) % 1000000:06d}",
            name=name,
            root_path=str(root_path),
            repository=repository,
            priority=config.priority,
            health=health,
            languages=languages,
            frameworks=frameworks,
            detected_capabilities=capabilities,
            config={
                "scan_depth": config.scan_depth,
                "excluded_dirs": config.excluded_dirs,
                "excluded_files": config.excluded_files,
                "file_size_limit_mb": config.file_size_limit_mb,
            },
            metadata={
                "git": git_metadata,
                "discovered_at": datetime.now().isoformat(),
            },
        )

        return project

    def _detect_project_name(self, root_path: Path) -> str:
        """Detect project name from various sources."""
        # Try package.json
        package_json = root_path / "package.json"
        if package_json.exists():
            try:
                import json

                data = json.loads(package_json.read_text())
                if "name" in data:
                    return data["name"]
            except (json.JSONDecodeError, OSError):
                pass

        # Try pyproject.toml (tomllib only: stdlib since 3.11, and
        # requires-python is >= 3.11 — the tomli fallback was dead code)
        pyproject = root_path / "pyproject.toml"
        if pyproject.exists():
            try:
                import tomllib

                data = tomllib.loads(pyproject.read_text())
                if "project" in data and "name" in data["project"]:
                    return data["project"]["name"]
                if (
                    "tool" in data
                    and "poetry" in data["tool"]
                    and "name" in data["tool"]["poetry"]
                ):
                    return data["tool"]["poetry"]["name"]
            except (tomllib.TOMLDecodeError, OSError, KeyError):
                pass

        # Try go.mod
        go_mod = root_path / "go.mod"
        if go_mod.exists():
            try:
                content = go_mod.read_text()
                match = re.search(r"module\s+(\S+)", content)
                if match:
                    return match.group(1).split("/")[-1]
            except (OSError, re.error, IndexError):
                pass

        # Fallback to directory name
        return root_path.name

    def _detect_repository(self, root_path: Path) -> str:
        """Detect repository type."""
        if (root_path / ".git").exists():
            return "git"
        if (root_path / ".hg").exists():
            return "mercurial"
        if (root_path / ".svn").exists():
            return "svn"
        return "none"

    def _detect_languages_frameworks(
        self, root_path: Path, config: ProjectConfig
    ) -> tuple[list[str], list[str]]:
        """Detect programming languages and frameworks."""
        languages = set()
        frameworks = set()

        # Language detection by file extensions
        lang_extensions = {
            "python": [".py", ".pyw", ".pyx", ".pyi"],
            "typescript": [".ts", ".tsx"],
            "javascript": [".js", ".jsx", ".mjs", ".cjs"],
            "rust": [".rs"],
            "go": [".go"],
            "java": [".java"],
            "kotlin": [".kt", ".kts"],
            "csharp": [".cs"],
            "cpp": [".cpp", ".cc", ".cxx", ".hpp", ".h"],
            "c": [".c", ".h"],
            "ruby": [".rb"],
            "php": [".php"],
            "swift": [".swift"],
            "dart": [".dart"],
            "scala": [".scala"],
            "clojure": [".clj", ".cljs"],
            "haskell": [".hs"],
            "elixir": [".ex", ".exs"],
            "erlang": [".erl", ".hrl"],
            "lua": [".lua"],
            "r": [".r", ".R"],
            "julia": [".jl"],
            "shell": [".sh", ".bash", ".zsh", ".fish"],
            "dockerfile": ["Dockerfile", "dockerfile"],
            "makefile": ["Makefile", "makefile"],
        }

        # Scan for files (limited depth)
        for file_path in self._iter_project_files(root_path, config):
            # Check languages
            for lang, exts in lang_extensions.items():
                if any(
                    file_path.name.endswith(ext) or file_path.name == ext
                    for ext in exts
                ):
                    languages.add(lang)

            # Check frameworks via package.json
            if file_path.name == "package.json":
                try:
                    data = json.loads(file_path.read_text())
                    deps = {
                        **data.get("dependencies", {}),
                        **data.get("devDependencies", {}),
                    }
                    if "react" in deps:
                        frameworks.add("react")
                    if "vue" in deps:
                        frameworks.add("vue")
                    if "@angular/core" in deps:
                        frameworks.add("angular")
                    if "svelte" in deps:
                        frameworks.add("svelte")
                    if "next" in deps:
                        frameworks.add("nextjs")
                    if "nuxt" in deps:
                        frameworks.add("nuxt")
                    if "express" in deps:
                        frameworks.add("express")
                    if "fastify" in deps:
                        frameworks.add("fastify")
                    if "nestjs" in str(deps).lower():
                        frameworks.add("nestjs")
                except (json.JSONDecodeError, OSError):
                    pass

            # Check Python frameworks
            if file_path.name in ("pyproject.toml", "requirements.txt", "setup.py"):
                try:
                    content = file_path.read_text()
                    if "fastapi" in content.lower():
                        frameworks.add("fastapi")
                    if "django" in content.lower():
                        frameworks.add("django")
                    if "flask" in content.lower():
                        frameworks.add("flask")
                    if "starlette" in content.lower():
                        frameworks.add("starlette")
                    if "pydantic" in content.lower():
                        frameworks.add("pydantic")
                except OSError:
                    pass

        return sorted(languages), sorted(frameworks)

    def _iter_project_files(self, root_path: Path, config: ProjectConfig):
        """Iterate project files respecting exclusions."""
        excluded_dirs = set(config.excluded_dirs)
        excluded_patterns = config.excluded_files
        max_depth = config.max_scan_depth
        max_size = config.file_size_limit_mb * 1024 * 1024

        for dirpath, dirnames, filenames in os.walk(root_path):
            # Check depth
            rel_path = Path(dirpath).relative_to(root_path)
            if len(rel_path.parts) > max_depth:
                dirnames.clear()
                continue

            # Filter excluded directories
            dirnames[:] = [d for d in dirnames if d not in excluded_dirs]

            for filename in filenames:
                file_path = Path(dirpath) / filename

                # Check excluded patterns
                if any(self._match_pattern(filename, pat) for pat in excluded_patterns):
                    continue

                # Check file size
                try:
                    if file_path.stat().st_size > max_size:
                        continue
                except OSError:
                    continue

                yield file_path

    def _match_pattern(self, filename: str, pattern: str) -> bool:
        """Match filename against pattern (supports * wildcard)."""
        if "*" not in pattern:
            return filename == pattern
        regex = pattern.replace(".", r"\.").replace("*", ".*")
        return re.fullmatch(regex, filename) is not None

    def _detect_capabilities(
        self, root_path: Path, languages: list[str], frameworks: list[str]
    ) -> list[str]:
        """Detect project capabilities."""
        capabilities = []

        # Language-based capabilities
        if "python" in languages:
            capabilities.extend(["backend", "scripting", "data-science"])
        if "typescript" in languages or "javascript" in languages:
            capabilities.extend(["frontend", "backend", "fullstack"])
        if "rust" in languages:
            capabilities.extend(["systems", "performance", "cli"])
        if "go" in languages:
            capabilities.extend(["backend", "microservices", "cli"])
        if "java" in languages or "kotlin" in languages:
            capabilities.extend(["enterprise", "backend"])
        if "csharp" in languages:
            capabilities.extend(["enterprise", "backend", "desktop"])
        if "cpp" in languages or "c" in languages:
            capabilities.extend(["systems", "embedded", "performance"])
        if "ruby" in languages:
            capabilities.extend(["backend", "web"])
        if "php" in languages:
            capabilities.extend(["backend", "web"])

        # Framework-based capabilities
        if "react" in frameworks or "vue" in frameworks or "svelte" in frameworks:
            capabilities.append("frontend")
        if "nextjs" in frameworks or "nuxt" in frameworks:
            capabilities.extend(["frontend", "ssr", "fullstack"])
        if "fastapi" in frameworks or "django" in frameworks or "flask" in frameworks:
            capabilities.extend(["backend", "api"])
        if "express" in frameworks or "nestjs" in frameworks:
            capabilities.extend(["backend", "api"])
        if "rails" in frameworks:
            capabilities.extend(["backend", "fullstack"])
        if "spring" in frameworks:
            capabilities.extend(["enterprise", "backend"])

        # Check for specific files indicating capabilities
        if (root_path / "Dockerfile").exists():
            capabilities.append("containerization")
        if (root_path / "docker-compose.yml").exists() or (
            root_path / "docker-compose.yaml"
        ).exists():
            capabilities.append("orchestration")
        if (root_path / ".github" / "workflows").exists():
            capabilities.append("ci-cd")
        if (root_path / "tests").exists() or (root_path / "test").exists():
            capabilities.append("testing")
        if (root_path / "docs").exists() or (root_path / "documentation").exists():
            capabilities.append("documentation")

        # Deduplicate
        return sorted(set(capabilities))

    def _detect_health(self, root_path: Path) -> ProjectHealth:
        """Detect project health status."""
        # Check for build failures, failing tests, etc.
        # This is a simplified version - in practice would run diagnostics
        has_build_config = any(
            [
                (root_path / "package.json").exists(),
                (root_path / "pyproject.toml").exists(),
                (root_path / "Cargo.toml").exists(),
                (root_path / "go.mod").exists(),
                (root_path / "pom.xml").exists(),
                (root_path / "build.gradle").exists(),
            ]
        )

        if not has_build_config:
            return ProjectHealth.UNKNOWN

        # Could check for:
        # - Failed CI runs (if integrated)
        # - TypeScript errors
        # - Lint errors
        # - Test failures
        # For now, return NEEDS_ATTENTION as default for active projects
        return ProjectHealth.NEEDS_ATTENTION

    def _get_git_metadata(self, root_path: Path) -> dict[str, Any]:
        """Get git repository metadata."""
        metadata = {}
        try:
            # Get current branch
            result = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                metadata["branch"] = result.stdout.strip()

            # Get status
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                changes = (
                    result.stdout.strip().split("\n") if result.stdout.strip() else []
                )
                metadata["uncommitted_changes"] = len(changes)
                metadata["has_uncommitted"] = len(changes) > 0

            # Get last commit
            result = subprocess.run(
                ["git", "log", "-1", "--format=%H%x1f%s%x1f%an%x1f%ad"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                # 0x1F (ASCII unit separator) cannot occur in a subject, author
                # or date, so a pipe in the commit subject cannot shift the
                # positional fields. `|` did exactly that: with `split("|", 3)`
                # a subject containing a pipe still produced four parts but put
                # the subject's tail into the author and the author into the
                # date - silently, since the length check still passed.
                parts = result.stdout.strip().split("\x1f", 3)
                if len(parts) == 4:
                    metadata["last_commit"] = {
                        "hash": parts[0],
                        "message": parts[1],
                        "author": parts[2],
                        "date": parts[3],
                    }

            # Get remotes
            result = subprocess.run(
                ["git", "remote", "-v"],
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                remotes = []
                for line in result.stdout.strip().split("\n"):
                    parts = line.split()
                    if len(parts) >= 2:
                        remotes.append({"name": parts[0], "url": parts[1]})
                metadata["remotes"] = remotes

        except (subprocess.CalledProcessError, OSError, UnicodeDecodeError) as e:
            logger.debug(f"Failed to get git metadata: {e}")

        return metadata

    def scan_project_incremental(self, project: Project) -> ScanResult:
        """Perform incremental scan of a project for changes."""
        # Monotonic, not wall-clock: this duration is RETURNED to the caller.
        # `time.time()` loses sub-microsecond resolution at the current epoch
        # (75% of consecutive samples measured identical, so a fast path rounded
        # to exactly 0.0) and steps BACKWARDS under NTP, which produced negative
        # durations. `time.monotonic()` has neither property.
        start_time = time.monotonic()
        config = load_autoschedule_config()

        # Find matching project config
        project_config = None
        for pc in config.projects:
            if (
                Path(pc.path).expanduser().resolve()
                == Path(project.root_path).resolve()
            ):
                project_config = pc
                break

        if not project_config:
            return ScanResult(project=project, errors=["No config found for project"])

        # Route through _discover_project, NOT _scan_project directly: the cache
        # window (scan_interval_minutes) lives in _discover_project, and this
        # method is named incremental. Calling _scan_project directly made every
        # call a FULL rescan AND left the engine's cache cold, so the two scan
        # paths in this module kept separate knowledge of the same project.
        new_project = self._discover_project(project_config)
        if not new_project:
            return ScanResult(project=project, errors=["Scan failed"])

        # Compare and update
        changes = self._compare_projects(project, new_project)
        project.last_scan = datetime.now()
        project.languages = new_project.languages
        project.frameworks = new_project.frameworks
        project.detected_capabilities = new_project.detected_capabilities
        project.health = new_project.health
        project.metadata.update(new_project.metadata)

        duration = time.monotonic() - start_time
        return ScanResult(
            project=project, tasks_found=len(changes), duration_seconds=duration
        )

    def _compare_projects(self, old: Project, new: Project) -> list[str]:
        """Compare two project profiles and return list of changes."""
        changes = []
        if old.languages != new.languages:
            changes.append(f"Languages changed: {old.languages} -> {new.languages}")
        if old.frameworks != new.frameworks:
            changes.append(f"Frameworks changed: {old.frameworks} -> {new.frameworks}")
        if old.detected_capabilities != new.detected_capabilities:
            changes.append(
                f"Capabilities changed: {old.detected_capabilities} -> {new.detected_capabilities}"
            )
        if old.health != new.health:
            changes.append(f"Health changed: {old.health} -> {new.health}")
        return changes
