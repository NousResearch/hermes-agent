"""AutoSchedule Jobs: subsystem smoke + unit tests.

Lives under ``tests/`` (not inside the ``autoschedule`` package) so the canonical
pytest layout collects it — ``python autoschedule/test_autoschedule.py`` can never
import the package, because a script run puts the package dir, not the repo root,
on ``sys.path``.
"""

import tempfile
from pathlib import Path

from autoschedule import (
    ProjectDiscoveryEngine,
    TaskDiscoveryEngine,
    TaskNormalizer,
    ProjectIntelligenceEngine,
    TaskPrioritizer,
    SkillResolver,
    SkillResolverConfig,
    AgentResolver,
    ModelRouter,
    HarnessResolver,
    JobPlanner,
    JobQueue,
    AutoScheduleScheduler,
    VerificationEngine,
    RecoveryEngine,
    ProjectConfig,
    AutoScheduleConfig,
    Task,
    TaskType,
    TaskSource,
    TaskStatus,
    Project,
    AgentType,
    ModelTier,
    VerificationType,
)


def test_project_discovery():
    """Test project discovery."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        # Create a simple Python project
        (root / "pyproject.toml").write_text("""
[project]
name = "test-project"
version = "1.0.0"
dependencies = ["requests"]
""")
        (root / "main.py").write_text("print('hello')")
        (root / "README.md").write_text("# Test Project\n\nThis is a test.")

        config = ProjectConfig(path=str(root), priority=8)
        engine = ProjectDiscoveryEngine()
        project = engine._scan_project(config)

        assert project is not None
        assert project.name == "test-project"
        assert "python" in project.languages


def test_task_discovery():
    """Test task discovery."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "main.py").write_text("""
def hello():
    # TODO: Implement this function
    pass

def buggy():
    # FIXME: This has a bug
    return 1 / 0
""")
        (root / "TODO.md").write_text("""
- [ ] Add tests
- [x] Fix bug
- [ ] Refactor code
""")

        project = Project.create("Test", str(root))
        engine = TaskDiscoveryEngine()
        tasks = engine.discover_tasks(project)

        assert len(tasks) >= 2  # TODO and FIXME
        todo_tasks = [t for t in tasks if t.source == TaskSource.TODO_COMMENT]
        assert len(todo_tasks) >= 2


def test_task_normalization():
    """Test task normalization and deduplication."""
    project = Project.create("Test", "/tmp")

    task1 = Task.create(
        project_id=project.project_id,
        title="Implement feature X",
        description="Add feature X to the system",
        source=TaskSource.TODO_COMMENT,
        source_reference="main.py:10",
    )

    task2 = Task.create(
        project_id=project.project_id,
        title="Implement feature X",
        description="Add feature X to the system",
        source=TaskSource.PLANNING_FILE,
        source_reference="TODO.md:1",
    )

    normalizer = TaskNormalizer()
    normalized = normalizer.normalize_tasks([task1, task2])
    unique, dups = normalizer.deduplicate_tasks(normalized)

    assert len(unique) == 1
    assert len(dups) == 1
    assert len(unique[0].metadata.get("sources", [])) == 2


def test_project_intelligence():
    """Test project intelligence analysis."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "pyproject.toml").write_text("""
[project]
name = "test-project"
dependencies = ["fastapi", "pydantic"]
""")
        (root / "main.py").write_text("from fastapi import FastAPI\napp = FastAPI()")

        project = Project.create("Test", str(root))
        project.languages = ["python"]
        project.frameworks = ["fastapi"]

        engine = ProjectIntelligenceEngine()
        analysis = engine.analyze_project(project)

        assert analysis["architecture"] is not None
        assert analysis["dependencies"] is not None
        assert "fastapi" in str(analysis["dependencies"].direct)


def test_dependency_parsing_layouts():
    """pyproject.toml parsing covers PEP 621, Poetry and truncated files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)

        # PEP 621: [project].dependencies + optional-dependencies
        (root / "pyproject.toml").write_text(
            '[project]\nname = "pep621"\ndependencies = ["fastapi>=0.100", "pydantic"]\n'
            '[project.optional-dependencies]\ndev = ["pytest"]\n',
            encoding="utf-8",
        )
        project = Project.create("P", str(root))
        deps = (
            ProjectIntelligenceEngine().analyze_project(project)["dependencies"].direct
        )
        assert {"fastapi", "pydantic", "pytest"} <= set(deps)
        # Version specifiers and extras markers must not leak into names
        assert not any(char in d for d in deps for char in "<>=;")

        # Poetry: dependencies live at the top level
        (root / "pyproject.toml").write_text(
            '[tool.poetry]\nname = "verse"\n'
            '[tool.poetry.dependencies]\npython = "^3.11"\nrequests = "^2.31"\n',
            encoding="utf-8",
        )
        project = Project.create("V", str(root))
        deps = (
            ProjectIntelligenceEngine().analyze_project(project)["dependencies"].direct
        )
        assert "requests" in deps

        # Malformed pyproject: skipped without raising, other sources still parse
        (root / "pyproject.toml").write_text(
            "[project\nname = broken", encoding="utf-8"
        )
        (root / "requirements.txt").write_text(
            "# comment\nflask>=2.0\n", encoding="utf-8"
        )
        project = Project.create("M", str(root))
        deps = (
            ProjectIntelligenceEngine().analyze_project(project)["dependencies"].direct
        )
        assert deps == ["flask"]


def test_task_prioritization():
    """Test task prioritization."""
    project = Project.create("Test", "/tmp")

    task1 = Task.create(
        project_id=project.project_id,
        title="Critical security fix",
        description="Fix critical vulnerability",
        source=TaskSource.DIAGNOSTICS,
        source_reference="security scan",
        task_type=TaskType.SECURITY,
        priority=9,
        impact=10,
        urgency=10,
    )

    task2 = Task.create(
        project_id=project.project_id,
        title="Update documentation",
        description="Update README",
        source=TaskSource.TODO_COMMENT,
        source_reference="README.md:1",
        task_type=TaskType.DOCUMENTATION,
        priority=3,
        impact=2,
        urgency=1,
    )

    prioritizer = TaskPrioritizer()
    context = {"project_priority": 8}
    prioritized = prioritizer.prioritize_tasks([task1, task2], context)

    assert prioritized[0].task_id == task1.task_id
    assert prioritized[0].priority_score > prioritized[1].priority_score


def _write_skill(
    skills_dir: Path,
    name: str,
    description: str,
    *,
    approved: bool = False,
    tags: tuple[str, ...] = (),
) -> None:
    pkg = skills_dir / name
    pkg.mkdir(parents=True)
    if approved:
        (pkg / ".approved").touch()
    lines = ["---", f"name: {name}", f"description: {description}"]
    if tags:
        lines.append("tags: [" + ", ".join(tags) + "]")
    lines += ["---", "", f"# {name}", "", "## usage notes"]
    (pkg / "SKILL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_skill_resolver():
    """Test skill resolution."""
    project = Project.create("Test", "/tmp")
    project.languages = ["python"]
    project.frameworks = ["fastapi"]

    task = Task.create(
        project_id=project.project_id,
        title="Implement FastAPI endpoint",
        description="Add new REST endpoint with authentication",
        source=TaskSource.PLANNING_FILE,
        source_reference="TODO.md:1",
        task_type=TaskType.FEATURE,
        required_skills=["fastapi", "authentication"],
    )

    resolver = SkillResolver()
    matches = resolver.resolve_skills(
        task, {"languages": ["python"], "frameworks": ["fastapi"]}
    )

    assert isinstance(matches, list)


def test_skill_capability_gate_blocks_missing_skills():
    """A required-but-unavailable skill must BLOCK and be named.

    Both queries used to read the trust-filtered ``resolve_skills`` output, where
    UNKNOWN matches are removed by default — so the gate answered (True, []) and
    get_missing_skills() returned [] for every task, missing or not.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_dir = Path(tmpdir) / "skills"
        skills_dir.mkdir()
        _write_skill(
            skills_dir, "pdf", "PDF handling skill", approved=True, tags=("pdf",)
        )

        resolver = SkillResolver(
            SkillResolverConfig(skills_dir=str(skills_dir), min_relevance_score=0.1)
        )

        missing_task = Task.create(
            project_id="p",
            title="Ship the quarterly export",
            description="No skill for this exists",
            source=TaskSource.PLANNING_FILE,
            source_reference="x:1",
            required_skills=["nonexistent-thing"],
        )
        ok, missing = resolver.can_execute_with_available_skills(missing_task)
        assert (ok, missing) == (False, ["nonexistent-thing"])
        assert resolver.get_missing_skills(missing_task) == ["nonexistent-thing"]

        available_task = Task.create(
            project_id="p",
            title="Convert this pdf export",
            description="Use the pdf skill",
            source=TaskSource.PLANNING_FILE,
            source_reference="x:2",
            required_skills=["pdf"],
        )
        ok, missing = resolver.can_execute_with_available_skills(available_task)
        assert (ok, missing) == (True, [])
        # The trusted skill is what resolve_skills returns for the executable task
        assert [m.skill_name for m in resolver.resolve_skills(available_task)] == [
            "pdf"
        ]


def test_skill_relevance_ignores_substring_tag_hits():
    """A short tag scores on a whole-word mention, not inside other words.

    'go' used to match inside 'going'/'algorithm', adding the full tag weight;
    with the trust boost that alone carried a phantom skill past the floor.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_dir = Path(tmpdir) / "skills"
        skills_dir.mkdir()
        _write_skill(skills_dir, "go", "Go tooling skill", approved=True, tags=("go",))
        resolver = SkillResolver(SkillResolverConfig(skills_dir=str(skills_dir)))

        unrelated = Task.create(
            project_id="p",
            title="Plan the going-forward roadmap",
            description="Algorithm choices for the scheduler",
            source=TaskSource.PLANNING_FILE,
            source_reference="x:1",
        )
        assert resolver.resolve_skills(unrelated) == []

        related = Task.create(
            project_id="p",
            title="Migrate the go module",
            description="Update the go toolchain",
            source=TaskSource.PLANNING_FILE,
            source_reference="x:2",
        )
        assert [m.skill_name for m in resolver.resolve_skills(related)] == ["go"]


def test_skill_index_is_not_mutated_across_tasks():
    """Relevance scores are per-task: resolving task B must not overwrite the
    SkillMatch objects task A's caller still holds (index entries are shared)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_dir = Path(tmpdir) / "skills"
        skills_dir.mkdir()
        _write_skill(
            skills_dir, "pdf", "PDF handling skill", approved=True, tags=("pdf",)
        )

        resolver = SkillResolver(
            SkillResolverConfig(skills_dir=str(skills_dir), min_relevance_score=0.1)
        )
        assert resolver._skill_index["pdf"].relevance_score == 0.0

        task_a = Task.create(
            project_id="p",
            title="Convert this pdf export",
            description="pdf work",
            source=TaskSource.PLANNING_FILE,
            source_reference="a:1",
            required_skills=["pdf"],
        )
        task_b = Task.create(
            project_id="p",
            title="Unrelated maintenance",
            description="nothing to match",
            source=TaskSource.PLANNING_FILE,
            source_reference="b:1",
            required_skills=[],
        )

        matches_a = resolver.resolve_skills(task_a)
        assert [m.skill_name for m in matches_a] == ["pdf"]
        score_after_a = matches_a[0].relevance_score
        assert score_after_a > 0

        resolver.resolve_skills(task_b)
        # Task A's returned copy keeps its own score; the index entry is untouched
        assert matches_a[0].relevance_score == score_after_a
        assert resolver._skill_index["pdf"].relevance_score == 0.0


def test_model_router():
    """Test model routing."""
    project = Project.create("Test", "/tmp")
    project.languages = ["python"]

    task = Task.create(
        project_id=project.project_id,
        title="Complex refactoring",
        description="Refactor core module with extensive changes",
        source=TaskSource.PLANNING_FILE,
        source_reference="TODO.md:1",
        task_type=TaskType.REFACTORING,
        complexity=8,
    )

    router = ModelRouter()
    candidate = router.route_model(task, {"languages": ["python"]})

    assert candidate.model is not None


def test_harness_resolver():
    """Test harness resolution."""
    project = Project.create("Test", "/tmp")
    project.languages = ["python", "typescript"]
    project.frameworks = ["fastapi", "react"]

    task = Task.create(
        project_id=project.project_id,
        title="Full-stack feature",
        description="Implement feature with backend and frontend",
        source=TaskSource.PLANNING_FILE,
        source_reference="TODO.md:1",
        task_type=TaskType.FEATURE,
    )

    resolver = HarnessResolver()
    profile = resolver.resolve_harness(task, {"languages": ["python", "typescript"]})

    assert profile is not None


def test_job_planner():
    """Test job planning."""
    project = Project.create("Test", "/tmp")
    project.languages = ["python"]
    project.frameworks = ["fastapi"]

    task = Task.create(
        project_id=project.project_id,
        title="Add new API endpoint",
        description="Implement REST endpoint with validation",
        source=TaskSource.PLANNING_FILE,
        source_reference="TODO.md:1",
        task_type=TaskType.FEATURE,
        required_skills=["fastapi", "pydantic"],
    )

    planner = JobPlanner()
    plan = planner.create_plan(
        task, {"languages": ["python"], "frameworks": ["fastapi"]}
    )

    assert plan is not None
    assert len(plan.steps) > 0
    assert plan.selected_model is not None
    assert plan.selected_harness is not None


def test_job_queue():
    """Test job queue."""
    queue = JobQueue()

    # Create a minimal plan
    from autoschedule.models import ExecutionPlan

    plan = ExecutionPlan.create(
        task_id="test_task",
        project_id="test_project",
        objective="Test",
    )

    from autoschedule.models import ScheduledJob, JobStatus

    job = ScheduledJob.create(
        task_id="test_task",
        project_id="test_project",
        plan=plan,
        priority=50,
    )

    # Enqueue
    assert queue.enqueue(job)

    # Get job
    retrieved = queue.get_job(job.job_id)
    assert retrieved is not None
    assert retrieved.job_id == job.job_id

    # Update
    job.status = JobStatus.RUNNING
    assert queue.update_job(job)
    retrieved = queue.get_job(job.job_id)
    assert retrieved.status == JobStatus.RUNNING


def test_scheduler():
    """Test scheduler initialization."""
    scheduler = AutoScheduleScheduler()
    status = scheduler.get_status()

    assert "running" in status
    assert "enabled" in status
    assert "mode" in status


def test_verification_engine():
    """Verification gating honors config (executing the pipeline runs real commands)."""
    engine = VerificationEngine()

    from autoschedule.models import ExecutionPlan, ScheduledJob

    plan = ExecutionPlan.create(
        task_id="test_task",
        project_id="test_project",
        objective="Test",
    )
    ScheduledJob.create(
        task_id="test_task",
        project_id="test_project",
        plan=plan,
        priority=50,
    )

    # Defaults require tests/build/typecheck/lint, not the security scan; the
    # gate must answer per type instead of running everything or nothing.
    assert engine._should_run_verification(VerificationType.UNIT_TESTS) is True
    assert engine._should_run_verification(VerificationType.BUILD) is True
    assert engine._should_run_verification(VerificationType.SECURITY_CHECK) is False
    # A required check must be able to fail the job (a red suite under
    # require_tests used to pass as COMPLETED); optional checks never block.
    assert engine._is_blocking_verification(VerificationType.TYPE_CHECK) is True
    assert engine._is_blocking_verification(VerificationType.BUILD) is True
    assert engine._is_blocking_verification(VerificationType.UNIT_TESTS) is True
    assert engine._is_blocking_verification(VerificationType.LINT) is True
    assert engine._is_blocking_verification(VerificationType.SECURITY_CHECK) is False


def test_recovery_engine():
    """Test failure categorization."""
    engine = RecoveryEngine()

    from autoschedule.models import ExecutionPlan, ScheduledJob

    plan = ExecutionPlan.create(
        task_id="test_task",
        project_id="test_project",
        objective="Test",
    )
    ScheduledJob.create(
        task_id="test_task",
        project_id="test_project",
        plan=plan,
        priority=50,
    )

    category = engine._categorize_failure("Connection timeout")
    assert category.value == "transient"

    category = engine._categorize_failure("Rate limit exceeded")
    assert category.value == "rate_limit"

    category = engine._categorize_failure("Model inference failed")
    assert category.value == "model_failure"
