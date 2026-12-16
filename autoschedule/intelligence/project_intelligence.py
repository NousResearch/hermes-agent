"""Project Intelligence - understands project context, architecture, and constraints."""

import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from autoschedule.config.schema import ProjectConfig
from autoschedule.models import Project, ProjectHealth

logger = logging.getLogger(__name__)


@dataclass
class ProjectIntelligenceConfig:
    """Configuration for project intelligence."""

    analyze_architecture: bool = True
    analyze_dependencies: bool = True
    analyze_constraints: bool = True
    analyze_goals: bool = True
    max_file_size_kb: int = 100


@dataclass
class ArchitectureInfo:
    """Project architecture information."""

    pattern: str = "unknown"  # monolith, microservices, modular, layered, etc.
    layers: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    entry_points: list[str] = field(default_factory=list)
    data_flow: dict[str, Any] = field(default_factory=dict)
    communication: list[str] = field(default_factory=list)  # REST, GraphQL, gRPC, etc.


@dataclass
class DependencyInfo:
    """Project dependency information."""

    direct: list[str] = field(default_factory=list)
    transitive: list[str] = field(default_factory=list)
    outdated: list[str] = field(default_factory=list)
    vulnerable: list[str] = field(default_factory=list)
    internal: list[str] = field(default_factory=list)
    external: list[str] = field(default_factory=list)


@dataclass
class ConstraintInfo:
    """Project constraints."""

    technical: list[str] = field(default_factory=list)
    business: list[str] = field(default_factory=list)
    regulatory: list[str] = field(default_factory=list)
    performance: list[str] = field(default_factory=list)
    security: list[str] = field(default_factory=list)
    compatibility: list[str] = field(default_factory=list)


@dataclass
class GoalInfo:
    """Project goals and objectives."""

    short_term: list[str] = field(default_factory=list)
    long_term: list[str] = field(default_factory=list)
    okrs: list[str] = field(default_factory=list)
    milestones: list[dict[str, Any]] = field(default_factory=list)
    success_metrics: list[str] = field(default_factory=list)


class ProjectIntelligenceEngine:
    """Analyzes project context, architecture, constraints, and goals."""

    def __init__(self, config: Optional[ProjectIntelligenceConfig] = None):
        self.config = config or ProjectIntelligenceConfig()

    def analyze_project(self, project: Project) -> dict[str, Any]:
        """Perform comprehensive project analysis."""
        analysis = {
            "architecture": None,
            "dependencies": None,
            "constraints": None,
            "goals": None,
            "risk_factors": [],
            "opportunities": [],
        }

        if self.config.analyze_architecture:
            analysis["architecture"] = self._analyze_architecture(project)

        if self.config.analyze_dependencies:
            analysis["dependencies"] = self._analyze_dependencies(project)

        if self.config.analyze_constraints:
            analysis["constraints"] = self._analyze_constraints(project)

        if self.config.analyze_goals:
            analysis["goals"] = self._analyze_goals(project)

        # Identify risk factors and opportunities
        analysis["risk_factors"] = self._identify_risks(project, analysis)
        analysis["opportunities"] = self._identify_opportunities(project, analysis)

        return analysis

    def _analyze_architecture(self, project: Project) -> ArchitectureInfo:
        """Analyze project architecture."""
        arch = ArchitectureInfo()
        root_path = Path(project.root_path)

        # Detect architecture pattern
        arch.pattern = self._detect_architecture_pattern(root_path, project)

        # Detect layers
        arch.layers = self._detect_layers(root_path)

        # Detect modules
        arch.modules = self._detect_modules(root_path)

        # Detect entry points
        arch.entry_points = self._detect_entry_points(root_path, project)

        # Detect communication patterns
        arch.communication = self._detect_communication(root_path, project)

        return arch

    def _detect_architecture_pattern(self, root_path: Path, project: Project) -> str:
        """Detect the architecture pattern."""
        # Check for microservices indicators
        if (root_path / "services").exists() or (root_path / "microservices").exists():
            return "microservices"

        # Check for modular monolith
        if (root_path / "modules").exists() or (root_path / "packages").exists():
            return "modular"

        # Check for layered architecture
        layers = self._detect_layers(root_path)
        if len(layers) >= 3:
            return "layered"

        # Check for clean architecture
        if any(
            d.exists()
            for d in [
                root_path / "domain",
                root_path / "application",
                root_path / "infrastructure",
                root_path / "interfaces",
            ]
        ):
            return "clean"

        # Check for feature-based
        if (root_path / "features").exists():
            return "feature-based"

        # Check for monorepo
        if (root_path / "packages").exists() or (root_path / "apps").exists():
            return "monorepo"

        return "monolith"

    def _detect_layers(self, root_path: Path) -> list[str]:
        """Detect architectural layers."""
        layers = []
        common_layers = [
            "presentation",
            "ui",
            "frontend",
            "web",
            "app",
            "application",
            "service",
            "services",
            "usecases",
            "domain",
            "core",
            "models",
            "entities",
            "infrastructure",
            "data",
            "repository",
            "repositories",
            "persistence",
            "database",
            "db",
            "api",
            "controllers",
            "routes",
            "handlers",
            "middleware",
            "interceptors",
        ]

        for layer in common_layers:
            if (root_path / layer).exists() and (root_path / layer).is_dir():
                layers.append(layer)

        return layers

    def _detect_modules(self, root_path: Path) -> list[str]:
        """Detect project modules/packages."""
        modules = []

        # Check common module directories
        for module_dir in ["modules", "packages", "libs", "components", "features"]:
            path = root_path / module_dir
            if path.exists() and path.is_dir():
                for item in path.iterdir():
                    if item.is_dir() and not item.name.startswith("."):
                        modules.append(f"{module_dir}/{item.name}")

        # Check for Python packages
        for item in root_path.iterdir():
            if item.is_dir() and not item.name.startswith("."):
                if (item / "__init__.py").exists() or (
                    item / "pyproject.toml"
                ).exists():
                    modules.append(item.name)

        # Check for npm workspaces
        if (root_path / "package.json").exists():
            try:
                pkg = json.loads((root_path / "package.json").read_text())
                workspaces = pkg.get("workspaces", [])
                if isinstance(workspaces, list):
                    modules.extend(workspaces)
                elif isinstance(workspaces, dict) and "packages" in workspaces:
                    modules.extend(workspaces["packages"])
            except (json.JSONDecodeError, OSError):
                pass

        return modules

    def _detect_entry_points(self, root_path: Path, project: Project) -> list[str]:
        """Detect application entry points."""
        entry_points = []

        # Python entry points
        for pattern in [
            "main.py",
            "app.py",
            "run.py",
            "server.py",
            "manage.py",
            "cli.py",
        ]:
            if (root_path / pattern).exists():
                entry_points.append(pattern)

        # Check pyproject.toml for entry points
        if (root_path / "pyproject.toml").exists():
            # tomllib is stdlib since 3.11 and requires-python is >=3.11:
            # the old tomli fallback branch was dead code in every supported
            # configuration (and a dependency the package never had).
            try:
                import tomllib

                data = tomllib.loads((root_path / "pyproject.toml").read_text())
                if "project" in data and "scripts" in data["project"]:
                    entry_points.extend(list(data["project"]["scripts"].keys()))
            except (tomllib.TOMLDecodeError, OSError):
                pass

        # Node.js entry points
        if (root_path / "package.json").exists():
            try:
                pkg = json.loads((root_path / "package.json").read_text())
                if "main" in pkg:
                    entry_points.append(pkg["main"])
                if "bin" in pkg:
                    entry_points.extend(
                        list(pkg["bin"].keys())
                        if isinstance(pkg["bin"], dict)
                        else [pkg["bin"]]
                    )
            except (json.JSONDecodeError, OSError):
                pass

        # Go entry points
        for item in root_path.glob("cmd/*/main.go"):
            entry_points.append(str(item.relative_to(root_path)))

        # Java entry points
        for item in root_path.glob("**/Main.java"):
            entry_points.append(str(item.relative_to(root_path)))

        return entry_points

    def _detect_communication(self, root_path: Path, project: Project) -> list[str]:
        """Detect communication patterns."""
        comm = []

        # Check for REST APIs
        if any(
            kw in str(project.frameworks).lower()
            for kw in ["express", "fastapi", "flask", "django", "spring", "rails"]
        ):
            comm.append("REST")

        # Check for GraphQL
        if any("graphql" in str(fw).lower() for fw in project.frameworks):
            comm.append("GraphQL")
        # Check for graphql files
        if list(root_path.glob("**/*graphql*")) or list(root_path.glob("**/*.graphql")):
            comm.append("GraphQL")

        # Check for gRPC
        if list(root_path.glob("**/*.proto")):
            comm.append("gRPC")

        # Check for WebSockets
        if any(
            "socket" in str(fw).lower() or "ws" in str(fw).lower()
            for fw in project.frameworks
        ):
            comm.append("WebSockets")

        # Check for message queues
        mq_indicators = ["rabbitmq", "kafka", "redis", "sqs", "pubsub", "nats"]
        if any(
            ind in str(project.detected_capabilities).lower() for ind in mq_indicators
        ):
            comm.append("Message Queue")

        return list(set(comm))

    def _analyze_dependencies(self, project: Project) -> DependencyInfo:
        """Analyze project dependencies."""
        deps = DependencyInfo()
        root_path = Path(project.root_path)

        # Node.js dependencies
        if (root_path / "package.json").exists():
            try:
                pkg = json.loads((root_path / "package.json").read_text())
                deps.direct.extend(list(pkg.get("dependencies", {}).keys()))
                deps.direct.extend(list(pkg.get("devDependencies", {}).keys()))
            except (json.JSONDecodeError, OSError):
                pass

        # Python dependencies (pip requirements files)
        for req_file in [
            "requirements.txt",
            "requirements-dev.txt",
            "requirements-prod.txt",
        ]:
            req_path = root_path / req_file
            if req_path.exists():
                try:
                    for line in req_path.read_text().split("\n"):
                        line = line.strip()
                        if not line or line.startswith(("#", "-")):
                            # comments and pip DIRECTIVES (-r include, -e
                            # editable, --index-url) are instructions to pip,
                            # not packages; reporting them manufactured phantom
                            # dependencies (and a phantom maintenance risk).
                            continue
                        if "://" in line:
                            # VCS / URL requirements name a source, not a package
                            continue
                        # Extract the package name: strip version specifiers AND
                        # extras, so "uvicorn[standard]==0.23.0" -> "uvicorn".
                        # The pyproject branch below already strips extras; this
                        # branch did not, so the graph carried a name that
                        # matches no package on any index.
                        name = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip()
                        if name:
                            deps.direct.append(name)
                except OSError:
                    pass

        # Rust dependencies
        if (root_path / "Cargo.toml").exists():
            # tomllib only: the tomli fallback was dead on every supported
            # Python (requires-python >= 3.11).
            try:
                import tomllib

                data = tomllib.loads((root_path / "Cargo.toml").read_text())
                if "dependencies" in data:
                    deps.direct.extend(list(data["dependencies"].keys()))
            except (tomllib.TOMLDecodeError, OSError):
                pass

        # Python pyproject.toml — the modern standard dependency file (PEP 621).
        # Absent handling here left every pyproject-only project with an empty
        # dependency graph (_analyze_dependencies was TOCTOU-free but blind).
        pyproject = root_path / "pyproject.toml"
        if pyproject.exists():
            # tomllib only (stdlib since 3.11; requires-python >= 3.11).
            try:
                import tomllib

                data = tomllib.loads(pyproject.read_text())
            except (tomllib.TOMLDecodeError, OSError):
                data = None
            if data is not None:
                project_table = data.get("project") or {}
                for dep in project_table.get("dependencies") or []:
                    # "fastapi>=0.100" -> "fastapi"; extras/markers stripped
                    name = re.split(r"[<>=!~;\[\s]", str(dep), maxsplit=1)[0].strip()
                    if name:
                        deps.direct.append(name)
                for group in (
                    project_table.get("optional-dependencies") or {}
                ).values():
                    for dep in group or []:
                        name = re.split(r"[<>=!~;\[\s]", str(dep), maxsplit=1)[
                            0
                        ].strip()
                        if name:
                            deps.direct.append(name)
                # Poetry layout: [tool.poetry.dependencies] (a bare top-level
                # [dependencies] table is the PEP 621 legacy alias)
                poetry_deps = (data.get("tool") or {}).get("poetry") or {}
                poetry_deps = (
                    poetry_deps.get("dependencies") or data.get("dependencies") or {}
                )
                deps.direct.extend(list(dict(poetry_deps).keys()))

        # Go dependencies
        if (root_path / "go.mod").exists():
            try:
                in_require_block = False
                for line in (root_path / "go.mod").read_text().split("\n"):
                    # a trailing "// indirect" marker is a comment, not part of
                    # the module path
                    if "//" in line:
                        line = line.split("//", 1)[0]
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if in_require_block:
                        if line == ")":
                            in_require_block = False
                        else:
                            deps.direct.append(parts[0])
                        continue
                    if parts[0] == "require":
                        if len(parts) == 2 and parts[1] == "(":
                            in_require_block = True
                        elif len(parts) >= 2:
                            # single-line form: require <module> <version>. The
                            # module is parts[1] — reporting parts[0] named the
                            # keyword "require" as the dependency and silently
                            # DROPPED the real module.
                            deps.direct.append(parts[1])
                        continue
                    # module / go / toolchain / exclude / replace / retract are
                    # DIRECTIVES: they announce the module or a constraint, not a
                    # dependency. The old blocklist only skipped "module" and
                    # "go ", so "require", ")", "toolchain" and "exclude" all
                    # reached deps.direct.
            except Exception:
                pass

        # Deduplicate
        deps.direct = list(set(deps.direct))

        return deps

    def _analyze_constraints(self, project: Project) -> ConstraintInfo:
        """Analyze project constraints."""
        constraints = ConstraintInfo()
        root_path = Path(project.root_path)

        # Technical constraints
        if "python" in project.languages:
            constraints.technical.append("Python version compatibility")
        if "typescript" in project.languages:
            constraints.technical.append("TypeScript strict mode")
        if "rust" in project.languages:
            constraints.technical.append("Rust edition compatibility")

        # Check for version constraints
        for f in ["pyproject.toml", "package.json", "Cargo.toml", "go.mod"]:
            path = root_path / f
            if path.exists():
                try:
                    content = path.read_text()
                    if "version" in content.lower():
                        constraints.technical.append(f"Version constraints in {f}")
                except OSError:
                    pass

        # Business constraints - check for license, contributing, etc.
        if (root_path / "LICENSE").exists() or (root_path / "LICENSE.md").exists():
            constraints.business.append("Open source license compliance")
        if (root_path / "CONTRIBUTING.md").exists():
            constraints.business.append("Contribution guidelines")

        # Security constraints
        if any(
            cap in project.detected_capabilities
            for cap in ["authentication", "api", "backend"]
        ):
            constraints.security.append("Authentication and authorization required")
        if "database" in project.detected_capabilities:
            constraints.security.append("Data protection and privacy")

        # Performance constraints
        if any(
            cap in project.detected_capabilities
            for cap in ["realtime", "high-performance", "low-latency"]
        ):
            constraints.performance.append("Low latency requirements")

        # Compatibility constraints
        if (
            "browser" in project.detected_capabilities
            or "frontend" in project.detected_capabilities
        ):
            constraints.compatibility.append("Cross-browser compatibility")

        return constraints

    def _analyze_goals(self, project: Project) -> GoalInfo:
        """Analyze project goals from documentation."""
        goals = GoalInfo()
        root_path = Path(project.root_path)

        # Check README for goals
        for readme in ["README.md", "README.rst", "README.txt", "README"]:
            readme_path = root_path / readme
            if readme_path.exists():
                try:
                    content = readme_path.read_text()
                    # Look for goal-like sections
                    goal_sections = re.findall(
                        r"##\s*(?:Goals?|Objectives?|Vision|Mission|Purpose|Aims?)\s*\n(.+?)(?:\n##|\Z)",
                        content,
                        re.IGNORECASE | re.DOTALL,
                    )
                    for section in goal_sections:
                        for line in section.split("\n"):
                            line = line.strip("- *").strip()
                            if line and len(line) > 10:
                                goals.short_term.append(line)
                    break
                except Exception:
                    pass

        # Check for roadmap/planning files
        for plan_file in ["ROADMAP.md", "PLAN.md", "VISION.md", "GOALS.md"]:
            path = root_path / plan_file
            if path.exists():
                try:
                    content = path.read_text()
                    # Extract milestones
                    milestones = re.findall(
                        r"(?:^|\n)[-*]\s*(?:\[.?\]\s*)?(.+?(?:by|due|target|deadline|Q[1-4]|20\d{2}).+?)(?:\n[-*]|\n##|\Z)",
                        content,
                        re.IGNORECASE | re.DOTALL,
                    )
                    for m in milestones:
                        goals.milestones.append(
                            {"description": m.strip()[:200], "source": plan_file}
                        )
                except Exception:
                    pass

        return goals

    def _identify_risks(self, project: Project, analysis: dict[str, Any]) -> list[str]:
        """Identify project risk factors."""
        risks = []

        # Architecture risks
        arch = analysis.get("architecture")
        if (
            arch
            and arch.pattern == "monolith"
            and len(project.detected_capabilities) > 5
        ):
            risks.append("Complex monolith - consider modularization")

        # Dependency risks
        deps = analysis.get("dependencies")
        if deps and len(deps.direct) > 50:
            risks.append(
                f"High dependency count ({len(deps.direct)}) - maintenance burden"
            )

        # Security risks
        constraints = analysis.get("constraints")
        if (
            constraints
            and "Authentication and authorization required" in constraints.security
        ):
            if not any("auth" in cap for cap in project.detected_capabilities):
                risks.append("Authentication required but not detected in capabilities")

        # Testing risks
        if "testing" not in project.detected_capabilities:
            risks.append("No testing capability detected")

        # Documentation risks
        if "documentation" not in project.detected_capabilities:
            risks.append("No documentation capability detected")

        # CI/CD risks
        if "ci-cd" not in project.detected_capabilities:
            risks.append("No CI/CD pipeline detected")

        return risks

    def _identify_opportunities(
        self, project: Project, analysis: dict[str, Any]
    ) -> list[str]:
        """Identify improvement opportunities."""
        opportunities = []

        # Architecture opportunities
        arch = analysis.get("architecture")
        if arch and arch.pattern == "monolith":
            opportunities.append("Consider extracting services for scalability")

        # Testing opportunities
        if "testing" not in project.detected_capabilities:
            opportunities.append("Add automated testing")

        # CI/CD opportunities
        if "ci-cd" not in project.detected_capabilities:
            opportunities.append("Set up CI/CD pipeline")

        # Documentation opportunities
        if "documentation" not in project.detected_capabilities:
            opportunities.append("Add project documentation")

        # Type safety opportunities
        if "javascript" in project.languages and "typescript" not in project.languages:
            opportunities.append("Consider migrating to TypeScript")

        # Container opportunities
        if "containerization" not in project.detected_capabilities:
            opportunities.append("Add Docker support for consistent deployments")

        return opportunities

    def get_project_context_for_task(
        self, project: Project, task: Any
    ) -> dict[str, Any]:
        """Get relevant project context for a specific task."""
        # This would be used by the skill/agent/model resolvers
        return {
            "project_id": project.project_id,
            "project_name": project.name,
            "languages": project.languages,
            "frameworks": project.frameworks,
            "capabilities": project.detected_capabilities,
            "architecture": project.metadata.get("architecture", {}),
            "constraints": project.metadata.get("constraints", {}),
            "root_path": project.root_path,
            "repository": project.repository,
        }
