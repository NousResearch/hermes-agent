"""Skill Resolution Engine - detects and selects required skills for tasks."""

import dataclasses
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError:
    yaml = None

from autoschedule.models import Task, SkillTrustLevel, TaskType, verification_key
from autoschedule.paths import hermes_subpath

logger = logging.getLogger(__name__)


@dataclass
class SkillResolverConfig:
    """Configuration for skill resolution.

    ``skills_dir=None`` (default) resolves to ``<active Hermes home>/skills`` via
    :func:`autoschedule.paths.hermes_subpath`; a configured absolute path wins.
    """

    skills_dir: Optional[str] = None
    min_relevance_score: float = 0.3
    max_skills_per_task: int = 10
    allow_unknown_skills: bool = False
    prefer_builtin: bool = True


@dataclass
class SkillMatch:
    """A skill match with relevance score."""

    skill_name: str
    skill_path: Path
    relevance_score: float
    trust_level: SkillTrustLevel
    description: str
    category: str = ""
    tags: list[str] = field(default_factory=list)
    required_by: list[str] = field(default_factory=list)


class SkillResolver:
    """Resolves required skills for tasks."""

    # Skill keywords mapping
    SKILL_KEYWORDS = {
        # Languages
        "python": ["python", "py", "django", "flask", "fastapi", "pandas", "numpy"],
        "typescript": ["typescript", "ts", "tsx", "angular", "react", "nextjs"],
        "javascript": ["javascript", "js", "jsx", "node", "npm", "yarn", "pnpm"],
        "rust": ["rust", "cargo", "rustlang"],
        "go": ["go", "golang", "go.mod"],
        "java": ["java", "spring", "maven", "gradle"],
        "kotlin": ["kotlin", "kt"],
        "csharp": ["csharp", "c#", ".net", "dotnet", "csproj"],
        "cpp": ["cpp", "c++", "cmake", "make"],
        "c": ["c ", "gcc", "clang"],
        "ruby": ["ruby", "rails", "gem", "bundler"],
        "php": ["php", "laravel", "composer", "symfony"],
        "swift": ["swift", "ios", "xcode"],
        "dart": ["dart", "flutter"],
        "scala": ["scala", "sbt"],
        "clojure": ["clojure", "lein", "clj"],
        "haskell": ["haskell", "ghc", "cabal"],
        "elixir": ["elixir", "phoenix", "mix"],
        "erlang": ["erlang", "otp"],
        "lua": ["lua", "luajit"],
        "r": ["r ", "rstats", "cran"],
        "julia": ["julia", "julialang"],
        "shell": ["bash", "shell", "sh ", "zsh", "fish"],
        # Frameworks
        "react": ["react", "jsx", "hooks", "nextjs", "gatsby", "remix"],
        "vue": ["vue", "nuxt", "vuetify"],
        "angular": ["angular", "ngrx", "rxjs"],
        "svelte": ["svelte", "sveltekit"],
        "django": ["django", "drf", "django-rest"],
        "flask": ["flask", "quart"],
        "fastapi": ["fastapi", "starlette", "pydantic"],
        "express": ["express", "koa", "fastify", "hono"],
        "spring": ["spring", "spring-boot", "spring-cloud"],
        "rails": ["rails", "active-record", "action-cable"],
        "laravel": ["laravel", "eloquent", "blade"],
        "dotnet": ["aspnet", "entity-framework", "ef core"],
        # Databases
        "postgresql": ["postgresql", "postgres", "psql"],
        "mysql": ["mysql", "mariadb"],
        "sqlite": ["sqlite"],
        "mongodb": ["mongodb", "mongo", "mongoose"],
        "redis": ["redis", "ioredis"],
        "database": [
            "sql",
            "orm",
            "database",
            "db",
            "migration",
            "prisma",
            "sqlalchemy",
            "gorm",
        ],
        # DevOps
        "docker": ["docker", "dockerfile", "container", "docker-compose"],
        "kubernetes": ["kubernetes", "k8s", "helm", "kubectl", "istio"],
        "ci-cd": [
            "ci",
            "cd",
            "github-actions",
            "gitlab-ci",
            "jenkins",
            "circleci",
            "travis",
        ],
        "terraform": ["terraform", "iac", "infrastructure-as-code"],
        "ansible": ["ansible", "playbook"],
        "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "rds"],
        "gcp": ["gcp", "google cloud", "cloud-run", "cloud-functions"],
        "azure": ["azure", "microsoft azure"],
        # Testing
        "testing": [
            "test",
            "pytest",
            "jest",
            "vitest",
            "mocha",
            "cypress",
            "playwright",
            "junit",
            "testng",
            "mockito",
            "testing-library",
        ],
        "unit-tests": ["unit test", "unit-test"],
        "integration-tests": [
            "integration test",
            "integration-test",
            "e2e",
            "end-to-end",
        ],
        "tdd": ["tdd", "test-driven"],
        # Security
        "security": [
            "security",
            "auth",
            "authentication",
            "authorization",
            "oauth",
            "oidc",
            "jwt",
            "ssl",
            "tls",
            "encryption",
            "vulnerability",
            "penetration",
        ],
        "oauth2": ["oauth2", "oauth 2", "openid connect", "oidc"],
        "authentication": [
            "authentication",
            "login",
            "signup",
            "session",
            "cookie",
            "token",
        ],
        # Frontend
        "frontend": [
            "frontend",
            "ui",
            "ux",
            "css",
            "scss",
            "tailwind",
            "bootstrap",
            "styled-components",
            "emotion",
            "responsive",
            "accessibility",
            "a11y",
        ],
        "ui-design": ["design", "figma", "sketch", "ui design", "user interface"],
        "accessibility": ["accessibility", "a11y", "wcag", "aria"],
        # Backend
        "backend": [
            "backend",
            "api",
            "rest",
            "graphql",
            "grpc",
            "microservice",
            "server",
            "service",
            "middleware",
            "webhook",
        ],
        "api-development": ["api design", "openapi", "swagger", "api development"],
        # Data Science / ML
        "machine-learning": [
            "machine learning",
            "ml",
            "ai",
            "neural network",
            "deep learning",
            "pytorch",
            "tensorflow",
            "keras",
            "scikit-learn",
            "huggingface",
        ],
        "data-science": [
            "data science",
            "pandas",
            "numpy",
            "jupyter",
            "analysis",
            "visualization",
        ],
        # Other
        "documentation": [
            "documentation",
            "docs",
            "readme",
            "markdown",
            "mkdocs",
            "sphinx",
            "technical writing",
            "api docs",
        ],
        "debugging": [
            "debug",
            "debugging",
            "troubleshoot",
            "profiling",
            "logging",
            "monitoring",
        ],
        "performance": [
            "performance",
            "optimization",
            "benchmark",
            "profiling",
            "caching",
        ],
        "refactoring": [
            "refactor",
            "refactoring",
            "clean code",
            "code quality",
            "technical debt",
        ],
        "code-review": ["code review", "pull request", "pr review", "review"],
        "architecture": [
            "architecture",
            "system design",
            "design patterns",
            "microservices",
            "event-driven",
            "domain-driven",
            "ddd",
        ],
        "devops": [
            "devops",
            "sre",
            "infrastructure",
            "deployment",
            "release",
            "observability",
        ],
        "monitoring": [
            "monitoring",
            "observability",
            "prometheus",
            "grafana",
            "datadog",
            "logging",
            "tracing",
            "metrics",
        ],
    }

    def __init__(self, config: Optional[SkillResolverConfig] = None):
        self.config = config or SkillResolverConfig()
        self._skill_cache: dict[str, list[SkillMatch]] = {}
        self._skill_index: dict[str, SkillMatch] = {}
        self._build_skill_index()

    def _build_skill_index(self):
        """Build index of available skills."""
        skills_dir = hermes_subpath(self.config.skills_dir, "skills")
        if not skills_dir.exists():
            logger.warning(f"Skills directory not found: {skills_dir}")
            return

        for skill_dir in skills_dir.rglob("*"):
            if not skill_dir.is_dir():
                continue

            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue

            try:
                match = self._parse_skill(skill_file, skill_dir)
                if match:
                    self._skill_index[match.skill_name] = match
                    logger.debug(f"Indexed skill: {match.skill_name}")
            except OSError as e:
                logger.debug(f"Failed to parse skill {skill_dir}: {e}")
            except Exception as e:
                if yaml and isinstance(e, yaml.YAMLError):
                    logger.debug(f"Failed to parse skill {skill_dir}: {e}")
                else:
                    raise

        logger.info(f"Built skill index with {len(self._skill_index)} skills")

    def _parse_skill(self, skill_file: Path, skill_dir: Path) -> Optional[SkillMatch]:
        """Parse a skill file and extract metadata."""
        try:
            content = skill_file.read_text(encoding="utf-8")

            # Extract frontmatter
            frontmatter_match = re.match(
                r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL
            )
            if not frontmatter_match:
                return None

            frontmatter = self._parse_frontmatter(frontmatter_match.group(1))
            if not isinstance(frontmatter, dict) or not frontmatter:
                return None

            name = frontmatter.get("name", skill_dir.name)
            description = frontmatter.get("description", "")
            category = frontmatter.get("category", "")

            # Determine trust level
            trust_level = self._determine_trust_level(skill_dir, frontmatter)

            # Extract tags from content
            tags = self._extract_tags(content, frontmatter)

            return SkillMatch(
                skill_name=name,
                skill_path=skill_dir,
                relevance_score=0.0,  # Will be calculated per task
                trust_level=trust_level,
                description=description,
                category=category,
                tags=tags,
            )
        except OSError as e:
            logger.debug(f"Failed to parse skill {skill_file}: {e}")
            return None
        except Exception as e:
            if yaml and isinstance(e, yaml.YAMLError):
                logger.debug(f"Failed to parse skill {skill_file}: {e}")
                return None
            raise

    def _parse_frontmatter(self, raw: str) -> dict:
        """SKILL.md frontmatter as a dict.

        PyYAML is optional: without it the resolver used to index NOTHING (each
        ``import yaml`` raised inside a per-skill ``except`` at debug level — an
        invisible empty index, so skill resolution silently no-opped). The
        fallback reads the flat ``key: value`` / inline-``[a, b]`` shapes this
        resolver consumes (name, description, category, tags); anything richer
        still needs PyYAML and yields {} rather than a wrong parse.
        """
        if yaml is not None:
            try:
                data = yaml.safe_load(raw)
            except yaml.YAMLError:
                return {}
            return data if isinstance(data, dict) else {}

        data = {}
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, _, value = stripped.partition(":")
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if value.startswith("[") and value.endswith("]"):
                items = [v.strip().strip("'\"") for v in value[1:-1].split(",")]
                data[key] = [v for v in items if v]
            else:
                data[key] = value.strip("'\"")
        return data

    def _determine_trust_level(
        self, skill_dir: Path, frontmatter: dict
    ) -> SkillTrustLevel:
        """Determine skill trust level."""
        # Built-in skills
        if "built-in" in str(skill_dir).lower() or frontmatter.get("builtin", False):
            return SkillTrustLevel.BUILTIN_TRUSTED

        # Check for user approval marker
        if (skill_dir / ".approved").exists():
            return SkillTrustLevel.USER_APPROVED

        # Check for verification
        if frontmatter.get("verified", False):
            return SkillTrustLevel.VERIFIED_THIRD_PARTY

        # Check if in user skills directory
        skills_root = hermes_subpath(self.config.skills_dir, "skills")
        try:
            skill_dir.relative_to(skills_root)
            return SkillTrustLevel.USER_APPROVED
        except ValueError:
            return SkillTrustLevel.UNKNOWN

    def _extract_tags(self, content: str, frontmatter: dict) -> list[str]:
        """Extract tags from skill content."""
        tags = frontmatter.get("tags", [])
        if isinstance(tags, str):
            tags = [tags]

        # Extract from headers
        header_tags = re.findall(r"^##\s+(.+)$", content, re.MULTILINE)
        tags.extend([h.lower().replace(" ", "-") for h in header_tags])

        return list(set(tags))

    def _resolve_all(
        self,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
        *,
        include_sub_minimum: bool = False,
    ) -> list[SkillMatch]:
        """Every candidate match for *task*, ranked and capped — NO trust filter.

        The capability queries (``get_missing_skills``,
        ``can_execute_with_available_skills``) must see UNKNOWN/UNTRUSTED
        matches: filtering them out first made both queries structurally
        always-green (a missing required skill was invisible to them).

        ``include_sub_minimum`` drops the relevance FLOOR for those queries.
        The floor is a ranking concern, not a trust one, but it was silently
        acting as a second trust filter: an UNTRUSTED skill's trust boost is
        -0.5, so its relevance is negative and the floor dropped it — making
        ``can_execute_with_available_skills`` answer (True, []) for a task that
        REQUIRES a distrusted skill. The most dangerous class was the one the
        gate could not see.
        """
        # Start with explicitly required skills
        required_skills = set(task.required_skills)

        # Infer skills from task
        inferred = self._infer_skills_from_task(task, project_context)
        required_skills.update(inferred)

        # Match against available skills
        matches = []
        for skill_name in required_skills:
            skill_matches = self._match_skill(skill_name, task, project_context)
            matches.extend(skill_matches)

        # Also find relevant skills not explicitly required
        relevant = self._find_relevant_skills(task, project_context)
        matches.extend(relevant)

        # Deduplicate by skill name
        seen = set()
        unique_matches = []
        for match in matches:
            if match.skill_name not in seen:
                seen.add(match.skill_name)
                unique_matches.append(match)

        # Sort by relevance
        unique_matches.sort(key=lambda m: m.relevance_score, reverse=True)

        # Limit
        unique_matches = unique_matches[: self.config.max_skills_per_task]

        # Filter by minimum relevance — a RANKING concern only. The capability
        # queries opt out: the floor was silently acting as a second trust
        # filter (see the docstring), dropping the UNTRUSTED skills the gate
        # exists to catch.
        if not include_sub_minimum:
            unique_matches = [
                m
                for m in unique_matches
                if m.relevance_score >= self.config.min_relevance_score
            ]

        return unique_matches

    def resolve_skills(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[SkillMatch]:
        """Resolve required skills for a task (trusted matches only by default)."""
        unique_matches = self._resolve_all(task, project_context)

        # Filter by trust level if not allowing unknown
        if not self.config.allow_unknown_skills:
            unique_matches = [
                m
                for m in unique_matches
                if m.trust_level
                in (
                    SkillTrustLevel.BUILTIN_TRUSTED,
                    SkillTrustLevel.USER_APPROVED,
                    SkillTrustLevel.VERIFIED_THIRD_PARTY,
                )
            ]

        logger.debug(f"Resolved {len(unique_matches)} skills for task {task.task_id}")
        return unique_matches

    def _infer_skills_from_task(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> set[str]:
        """Infer skills from task title, description, and context."""
        inferred = set()

        # Combine text for analysis
        text = f"{task.title} {task.description}".lower()

        # Add project languages
        if project_context:
            for lang in project_context.get("languages", []):
                inferred.add(lang)

            for fw in project_context.get("frameworks", []):
                inferred.add(fw)

        # Match keywords on token boundaries. Plain substring matching made
        # short keywords fire inside longer words ("r " inside "for this"
        # inferred an R skill; "ts" inside unrelated words inferred TypeScript),
        # polluting the candidate set with phantom skills.
        for skill, keywords in self.SKILL_KEYWORDS.items():
            for keyword in keywords:
                if re.search(
                    rf"(?<!\w){re.escape(keyword.strip().lower())}(?!\w)", text
                ):
                    inferred.add(skill)
                    break

        # Task type specific skills
        if task.task_type == TaskType.TESTING:
            inferred.add("testing")
        elif task.task_type == TaskType.SECURITY:
            inferred.add("security")
        elif task.task_type == TaskType.DOCUMENTATION:
            inferred.add("documentation")
        elif task.task_type == TaskType.DEPLOYMENT:
            inferred.add("devops")
        elif task.task_type == TaskType.REFACTORING:
            inferred.add("refactoring")

        # Verification requirements — tolerate both VerificationType members
        # and the plain strings task discovery actually stores ("unit-tests"):
        # the model's dataclass does not coerce, and `vr.value` on a str crashed
        # every planning cycle (the cycle-wide except swallowed it per task).
        for vr in task.verification_requirements:
            vr_key = verification_key(vr)
            if vr_key in ("unit_tests", "unit_test"):
                inferred.add("testing")
            elif vr_key == "lint":
                inferred.add("code-review")
            elif vr_key == "security_check":
                inferred.add("security")

        return inferred

    def _match_skill(
        self,
        skill_name: str,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
    ) -> list[SkillMatch]:
        """Match a skill name against available skills."""
        matches = []

        # Exact match
        if skill_name in self._skill_index:
            match = self._score_match(
                self._skill_index[skill_name], task, project_context
            )
            matches.append(match)
            return matches

        # Fuzzy match
        for indexed_name, match in self._skill_index.items():
            if self._fuzzy_match(skill_name, indexed_name):
                matches.append(self._score_match(match, task, project_context))

        # If no match found, create a placeholder for missing skill
        if not matches:
            matches.append(
                SkillMatch(
                    skill_name=skill_name,
                    skill_path=Path(""),
                    relevance_score=0.5,
                    trust_level=SkillTrustLevel.UNKNOWN,
                    description=f"Missing skill: {skill_name}",
                    required_by=[task.task_id],
                )
            )

        return matches

    def _find_relevant_skills(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[SkillMatch]:
        """Find skills relevant to the task but not explicitly required."""
        matches = []

        for skill_name, match in self._skill_index.items():
            relevance = self._calculate_relevance(match, task, project_context)
            if relevance >= self.config.min_relevance_score:
                matches.append(dataclasses.replace(match, relevance_score=relevance))

        return matches

    def _score_match(
        self,
        match: SkillMatch,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
    ) -> SkillMatch:
        """A COPY of *match* carrying this task's relevance score.

        Index entries are shared across tasks and resolutions: mutating them in
        place leaked one task's score into every later task's results (and let
        callers mutate the index through returned objects).
        """
        return dataclasses.replace(
            match,
            relevance_score=self._calculate_relevance(match, task, project_context),
        )

    @staticmethod
    def _text_mentions(term: str, text: str) -> bool:
        """Whole-term mention test.

        Substring matching let short tags score on unrelated words ('go' matched
        'going'/'algorithm', 'r' matched 'for'), inflating relevance for skills
        the task never mentions. Multi-word terms tolerate spelling variants, so
        a 'code-review' tag matches 'code review' prose.
        """
        term = term.strip().lower()
        if not term:
            return False
        parts = [re.escape(part) for part in re.split(r"[\s_-]+", term) if part]
        if not parts:
            return False
        joiner = r"[\s_-]+"
        return re.search(rf"(?<!\w){joiner.join(parts)}(?!\w)", text) is not None

    def _calculate_relevance(
        self,
        match: SkillMatch,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
    ) -> float:
        """Calculate relevance score for a task."""
        score = 0.0

        # Check tags against task text (whole-term mentions, not substrings)
        text = f"{task.title} {task.description}".lower()
        for tag in match.tags:
            if self._text_mentions(tag, text):
                score += 0.2

        # Check category
        if match.category and self._text_mentions(match.category, text):
            score += 0.3

        # Check description keywords
        desc_words = set(match.description.lower().split())
        task_words = set(text.split())
        overlap = len(desc_words & task_words)
        score += min(overlap * 0.05, 0.5)

        # Boost for project context
        if project_context:
            for lang in project_context.get("languages", []):
                if lang in match.tags or lang in match.skill_name.lower():
                    score += 0.3
            for fw in project_context.get("frameworks", []):
                if fw in match.tags or fw in match.skill_name.lower():
                    score += 0.3

        # Boost for trust level
        trust_boost = {
            SkillTrustLevel.BUILTIN_TRUSTED: 0.2,
            SkillTrustLevel.USER_APPROVED: 0.15,
            SkillTrustLevel.VERIFIED_THIRD_PARTY: 0.1,
            SkillTrustLevel.UNKNOWN: 0.0,
            SkillTrustLevel.UNTRUSTED: -0.5,
        }
        score += trust_boost.get(match.trust_level, 0.0)

        return min(1.0, score)

    def _fuzzy_match(self, query: str, target: str) -> bool:
        """Fuzzy match skill names."""
        query = query.lower().replace("-", "").replace("_", "")
        target = target.lower().replace("-", "").replace("_", "")

        if query in target or target in query:
            return True

        # Levenshtein-like similarity
        from difflib import SequenceMatcher

        return SequenceMatcher(None, query, target).ratio() > 0.8

    def get_missing_skills(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[str]:
        """Get list of required skills that are not available.

        Runs on the UNFILTERED candidate set: the trusted-only ``resolve_skills``
        output hides UNKNOWN matches, so this used to return [] for every task.
        ``include_sub_minimum`` also opts out of the relevance floor, which was
        dropping the untrusted entries this query must report.
        """
        matches = self._resolve_all(task, project_context, include_sub_minimum=True)
        return [
            m.skill_name
            for m in matches
            if m.trust_level == SkillTrustLevel.UNKNOWN or not m.skill_path.exists()
        ]

    def can_execute_with_available_skills(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> tuple[bool, list[str]]:
        """Check if task can be executed with available skills.

        Same unfiltered basis: a required-but-missing skill must BLOCK, not be
        filtered into invisibility (the gate always answered (True, []) before).
        The relevance floor is opted out of as well — it dropped UNTRUSTED
        skills (whose trust boost is negative), so the gate answered (True, [])
        for a task that REQUIRES a distrusted skill.
        """
        matches = self._resolve_all(task, project_context, include_sub_minimum=True)
        missing = [
            m.skill_name
            for m in matches
            if m.trust_level == SkillTrustLevel.UNKNOWN
            or m.trust_level == SkillTrustLevel.UNTRUSTED
        ]

        return len(missing) == 0, missing

    def refresh_skill_index(self):
        """Refresh the skill index."""
        self._skill_index.clear()
        self._build_skill_index()
