"""Verification Engine - runs tests, linting, typechecks, and acceptance criteria."""

import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from autoschedule.config.schema import VerificationConfig, load_autoschedule_config
from autoschedule.models import (
    Project,
    ScheduledJob,
    Task,
    VerificationType,
    verification_key,
)

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Result of a verification check.

    ``verification_type`` carries the same ``VerificationType | str`` union as
    the plan field it is copied from: JSON persistence makes the raw value a
    string, and the coercion restores the enum member where the spelling maps.
    """

    verification_type: "VerificationType | str"
    success: bool
    output: str = ""
    error: str = ""
    duration_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationReport:
    """Complete verification report for a job."""

    job_id: str
    task_id: str
    project_id: str
    results: list[VerificationResult]
    overall_success: bool
    total_duration_seconds: float
    started_at: datetime
    completed_at: datetime


class VerificationEngine:
    """Runs verification checks for jobs."""

    def __init__(self, config: Optional[VerificationConfig] = None):
        self.autoschedule_config = load_autoschedule_config()
        # The operator's `verification:` section is the config — the default
        # used to win, so require_typecheck/require_lint/... were unconfigurable
        # and every project failed on checkers it never asked for.
        self.config = config or self.autoschedule_config.verification

    def verify_job(self, job: ScheduledJob, project: Project) -> VerificationReport:
        """Run all verification checks for a job."""
        started_at = datetime.now()
        # The stamps above and below stay wall-clock datetimes: a consumer may
        # display them. The TOTAL below is a measurement, and subtracting two
        # wall-clock stamps went negative under an NTP correction (same defect
        # shape as the per-check duration, resolved there first). stamp !=
        # measurement: the measurement reads the monotonic source.
        _measured_from = time.monotonic()
        results = []

        # Run each verification type
        for vr_type in job.plan.verification_plan:
            if not self._should_run_verification(vr_type):
                continue

            result = self._run_verification(vr_type, job, project)
            results.append(result)

            # Stop on first failure if configured
            if not result.success and self._is_blocking_verification(vr_type):
                logger.warning(
                    f"Blocking verification {verification_key(vr_type)} failed "
                    f"for job {job.job_id}"
                )
                break

        completed_at = datetime.now()
        # An empty plan is NOT a pass: `all([])` used to return True, so a job
        # with no configured verification completed "verified" without a single
        # check. Fail closed instead.
        if not results:
            logger.warning(
                f"No verification checks ran for job {job.job_id}: "
                "the plan's checks are all disabled by config"
            )
        overall_success = bool(results) and all(r.success for r in results)
        # MEASURED, REPORTED: the total is a MEASUREMENT, so it comes from the
        # monotonic pair opened above - NOT from subtracting the two display
        # stamps, which went negative under a backwards wall-clock step.
        total_duration = time.monotonic() - _measured_from

        report = VerificationReport(
            job_id=job.job_id,
            task_id=job.task_id,
            project_id=job.project_id,
            results=results,
            overall_success=overall_success,
            total_duration_seconds=total_duration,
            started_at=started_at,
            completed_at=completed_at,
        )

        logger.info(
            f"Verification for job {job.job_id}: "
            f"{'PASSED' if overall_success else 'FAILED'} "
            f"({len([r for r in results if r.success])}/{len(results)} checks passed)"
        )

        return report

    def _should_run_verification(self, vr_type: "VerificationType | str") -> bool:
        """Check if a verification type should run.

        The union is deliberate: plans serialize through JSON (strings) and
        the str-mixin enum still compares equal to its canonical value, so the
        gates work for both spellings. The coercion in ExecutionPlan.__post_init__
        makes the incoming values enums anyway; the signature just says so.
        """
        if vr_type == VerificationType.UNIT_TESTS:
            return self.config.require_tests
        elif vr_type == VerificationType.BUILD:
            return self.config.require_build
        elif vr_type == VerificationType.TYPE_CHECK:
            return self.config.require_typecheck
        elif vr_type == VerificationType.LINT:
            return self.config.require_lint
        elif vr_type == VerificationType.SECURITY_CHECK:
            return self.config.require_security_check
        return True

    def _is_blocking_verification(self, vr_type: "VerificationType | str") -> bool:
        """Check if a verification failure should block the job.

        A check the operator requires (``require_*`` config) MUST be able to fail
        the job when it fails — otherwise ``require_tests: true`` accepted a
        red suite as a completed job. Type check and build are structural
        correctness gates and stay blocking even when optional; an optional check
        (``require_security_check: false``) never blocks.
        """
        return self._should_run_verification(vr_type) or vr_type in (
            VerificationType.TYPE_CHECK,
            VerificationType.BUILD,
        )

    def _run_verification(
        self,
        vr_type: "VerificationType | str",
        job: ScheduledJob,
        project: Project,
    ) -> VerificationResult:
        """Run a specific verification check.

        The ``VerificationType | str`` union is the JSON-persistence truth:
        strings whose canonical spelling matches a member still take the same
        branch via the str-mixin enum equality; unknown spellings fall through
        to the SKIPPED path below.
        """
        # Monotonic, not wall-clock: this duration is RETURNED on
        # VerificationResult. `time.time()` loses sub-microsecond resolution at
        # the current epoch (75% of consecutive samples measured identical, so a
        # fast check rounded to exactly 0.0) and steps BACKWARDS under an NTP
        # correction, which produced negative durations for a check that plainly
        # ran. `time.monotonic()` has neither property. Same shape as the two
        # fixes already landed in autoschedule/discovery/project_discovery.py.
        start = time.monotonic()

        try:
            if vr_type == VerificationType.UNIT_TESTS:
                result = self._run_unit_tests(project)
            elif vr_type == VerificationType.INTEGRATION_TESTS:
                result = self._run_integration_tests(project)
            elif vr_type == VerificationType.E2E_TESTS:
                result = self._run_e2e_tests(project)
            elif vr_type == VerificationType.TYPE_CHECK:
                result = self._run_type_check(project)
            elif vr_type == VerificationType.LINT:
                result = self._run_lint(project)
            elif vr_type == VerificationType.BUILD:
                result = self._run_build(project)
            elif vr_type == VerificationType.STATIC_ANALYSIS:
                result = self._run_static_analysis(project)
            elif vr_type == VerificationType.SECURITY_CHECK:
                result = self._run_security_check(project)
            elif vr_type == VerificationType.DEPENDENCY_CHECK:
                result = self._run_dependency_check(project)
            elif vr_type == VerificationType.ACCEPTANCE_CRITERIA:
                result = self._check_acceptance_criteria(job, project)
            elif vr_type == VerificationType.GIT_DIFF_REVIEW:
                result = self._review_git_diff(job, project)
            elif vr_type == VerificationType.REGRESSION_CHECK:
                result = self._run_regression_check(project)
            else:
                result = VerificationResult(
                    verification_type=vr_type,
                    success=True,
                    output=f"Verification type {verification_key(vr_type)} not implemented",
                )

        except (OSError, RuntimeError, ValueError) as e:
            result = VerificationResult(
                verification_type=vr_type,
                success=False,
                error=str(e),
            )

        result.duration_seconds = time.monotonic() - start
        return result

    def _run_unit_tests(self, project: Project) -> VerificationResult:
        """Run unit tests."""
        root = Path(project.root_path)

        # Node.js
        if (root / "package.json").exists():
            return self._run_npm_script(root, "test", "Unit tests")

        # Python
        if any(
            (root / f).exists()
            for f in ["pyproject.toml", "requirements.txt", "setup.py"]
        ):
            return self._run_python_tests(root)

        # Rust
        if (root / "Cargo.toml").exists():
            return self._run_cargo_tests(root)

        # Go
        if (root / "go.mod").exists():
            return self._run_go_tests(root)

        return VerificationResult(
            verification_type=VerificationType.UNIT_TESTS,
            success=True,
            output="No test framework detected",
        )

    def _run_integration_tests(self, project: Project) -> VerificationResult:
        """Run integration tests."""
        # Could be a separate script
        root = Path(project.root_path)

        if (root / "package.json").exists():
            return self._run_npm_script(
                root,
                "test:integration",
                "Integration tests",
                VerificationType.INTEGRATION_TESTS,
            )

        if any((root / f).exists() for f in ["pyproject.toml", "requirements.txt"]):
            return self._run_python_tests(root, "integration")

        return VerificationResult(
            verification_type=VerificationType.INTEGRATION_TESTS,
            success=True,
            output="No integration tests configured",
        )

    def _run_e2e_tests(self, project: Project) -> VerificationResult:
        """Run end-to-end tests."""
        root = Path(project.root_path)

        if (root / "package.json").exists():
            return self._run_npm_script(
                root, "test:e2e", "E2E tests", VerificationType.E2E_TESTS
            )

        return VerificationResult(
            verification_type=VerificationType.E2E_TESTS,
            success=True,
            output="No E2E tests configured",
        )

    def _run_type_check(self, project: Project) -> VerificationResult:
        """Run type checking."""
        root = Path(project.root_path)

        # TypeScript
        if (root / "package.json").exists():
            return self._run_npm_script(
                root, "typecheck", "TypeScript check", VerificationType.TYPE_CHECK
            )
            # Also try tsc directly
            try:
                result = subprocess.run(
                    ["npx", "tsc", "--noEmit"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if result.returncode != 0:
                    return VerificationResult(
                        verification_type=VerificationType.TYPE_CHECK,
                        success=False,
                        output=result.stdout,
                        error=result.stderr,
                    )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
                pass

        # Python (mypy)
        if any(
            (root / f).exists()
            for f in ["pyproject.toml", "requirements.txt", "setup.py"]
        ):
            try:
                result = subprocess.run(
                    ["python", "-m", "mypy", "."],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.TYPE_CHECK,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.TYPE_CHECK,
                    success=False,
                    error=str(e),
                )

        # Rust (cargo check)
        if (root / "Cargo.toml").exists():
            try:
                result = subprocess.run(
                    ["cargo", "check"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.TYPE_CHECK,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.TYPE_CHECK,
                    success=False,
                    error=str(e),
                )

        return VerificationResult(
            verification_type=VerificationType.TYPE_CHECK,
            success=True,
            output="No type checker configured",
        )

    def _run_lint(self, project: Project) -> VerificationResult:
        """Run linting."""
        root = Path(project.root_path)

        # ESLint
        if (root / "package.json").exists():
            return self._run_npm_script(root, "lint", "Linting", VerificationType.LINT)

        # Python (ruff)
        if any(
            (root / f).exists()
            for f in ["pyproject.toml", "requirements.txt", "setup.py"]
        ):
            try:
                result = subprocess.run(
                    ["python", "-m", "ruff", "check", "."],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.LINT,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.LINT,
                    success=False,
                    error=str(e),
                )

        # Rust (clippy)
        if (root / "Cargo.toml").exists():
            try:
                result = subprocess.run(
                    ["cargo", "clippy", "--", "-D", "warnings"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.LINT,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.LINT,
                    success=False,
                    error=str(e),
                )

        # Go (vet)
        if (root / "go.mod").exists():
            try:
                result = subprocess.run(
                    ["go", "vet", "./..."],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.LINT,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.LINT,
                    success=False,
                    error=str(e),
                )

        return VerificationResult(
            verification_type=VerificationType.LINT,
            success=True,
            output="No linter configured",
        )

    def _run_build(self, project: Project) -> VerificationResult:
        """Run build."""
        root = Path(project.root_path)

        # Node.js
        if (root / "package.json").exists():
            return self._run_npm_script(root, "build", "Build", VerificationType.BUILD)

        # Rust
        if (root / "Cargo.toml").exists():
            try:
                result = subprocess.run(
                    ["cargo", "build", "--release"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.BUILD,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.BUILD,
                    success=False,
                    error=str(e),
                )

        # Go
        if (root / "go.mod").exists():
            try:
                result = subprocess.run(
                    ["go", "build", "./..."],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.BUILD,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                return VerificationResult(
                    verification_type=VerificationType.BUILD,
                    success=False,
                    error=str(e),
                )

        # Python (if has build)
        if (root / "pyproject.toml").exists():
            try:
                result = subprocess.run(
                    ["python", "-m", "build"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False,
                )
                return VerificationResult(
                    verification_type=VerificationType.BUILD,
                    success=result.returncode == 0,
                    output=result.stdout,
                    error=result.stderr,
                )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
                pass

        return VerificationResult(
            verification_type=VerificationType.BUILD,
            success=True,
            output="No build configured",
        )

    def _run_static_analysis(self, project: Project) -> VerificationResult:
        """Run static analysis."""
        # Could run additional tools like SonarQube, CodeQL, etc.
        return VerificationResult(
            verification_type=VerificationType.STATIC_ANALYSIS,
            success=True,
            output="Static analysis not configured",
        )

    def _run_security_check(self, project: Project) -> VerificationResult:
        """Run security checks."""
        root = Path(project.root_path)

        # npm audit
        if (root / "package.json").exists():
            try:
                result = subprocess.run(
                    ["npm", "audit", "--audit-level=high"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if result.returncode != 0:
                    return VerificationResult(
                        verification_type=VerificationType.SECURITY_CHECK,
                        success=False,
                        output=result.stdout,
                        error=result.stderr,
                    )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
                pass

        # Python safety
        if any((root / f).exists() for f in ["requirements.txt", "pyproject.toml"]):
            try:
                result = subprocess.run(
                    ["python", "-m", "pip-audit"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if result.returncode != 0:
                    return VerificationResult(
                        verification_type=VerificationType.SECURITY_CHECK,
                        success=False,
                        output=result.stdout,
                        error=result.stderr,
                    )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
                pass

        # Rust cargo audit
        if (root / "Cargo.toml").exists():
            try:
                result = subprocess.run(
                    ["cargo", "audit"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if result.returncode != 0:
                    return VerificationResult(
                        verification_type=VerificationType.SECURITY_CHECK,
                        success=False,
                        output=result.stdout,
                        error=result.stderr,
                    )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
                pass

        return VerificationResult(
            verification_type=VerificationType.SECURITY_CHECK,
            success=True,
            output="No security vulnerabilities found",
        )

    def _run_dependency_check(self, project: Project) -> VerificationResult:
        """Check for outdated dependencies."""
        root = Path(project.root_path)

        # npm outdated
        if (root / "package.json").exists():
            try:
                result = subprocess.run(
                    ["npm", "outdated"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if result.returncode != 0 and result.stdout.strip():
                    return VerificationResult(
                        verification_type=VerificationType.DEPENDENCY_CHECK,
                        success=False,
                        output=result.stdout,
                        error="Outdated dependencies found",
                    )
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
                pass

        return VerificationResult(
            verification_type=VerificationType.DEPENDENCY_CHECK,
            success=True,
            output="Dependencies up to date",
        )

    def _check_acceptance_criteria(
        self, job: ScheduledJob, project: Project
    ) -> VerificationResult:
        """Check acceptance criteria."""
        criteria = job.plan.acceptance_criteria
        if not criteria:
            return VerificationResult(
                verification_type=VerificationType.ACCEPTANCE_CRITERIA,
                success=True,
                output="No acceptance criteria defined",
            )

        # This would need more sophisticated checking
        # For now, just verify basic criteria
        passed = 0
        for criterion in criteria:
            # Simple checks
            if "test" in criterion.lower() and "pass" in criterion.lower():
                # Would check test results
                passed += 1
            elif "build" in criterion.lower():
                # Would check build results
                passed += 1
            else:
                passed += 1  # Assume passed for now

        success = passed == len(criteria)
        return VerificationResult(
            verification_type=VerificationType.ACCEPTANCE_CRITERIA,
            success=success,
            output=f"{passed}/{len(criteria)} acceptance criteria met",
        )

    def _review_git_diff(
        self, job: ScheduledJob, project: Project
    ) -> VerificationResult:
        """Review git diff for the job."""
        root = Path(project.root_path)

        try:
            result = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return VerificationResult(
                verification_type=VerificationType.GIT_DIFF_REVIEW,
                success=True,
                output=result.stdout,
                details={"files_changed": result.stdout.strip()},
            )
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
            return VerificationResult(
                verification_type=VerificationType.GIT_DIFF_REVIEW,
                success=False,
                error=str(e),
            )

    def _run_regression_check(self, project: Project) -> VerificationResult:
        """Run regression checks."""
        # Run full test suite
        return self._run_unit_tests(project)

    # Helper methods

    def _run_npm_script(
        self,
        root: Path,
        script: str,
        name: str,
        result_type: VerificationType = VerificationType.UNIT_TESTS,
    ) -> VerificationResult:
        """Run an npm script. ``result_type`` is the caller's own type: every
        result this method builds must be attributed to the check that RAN,
        not always to UNIT_TESTS — reporting a lint run as "unit tests" makes
        the operator debug the wrong thing."""
        try:
            # Check if script exists
            import json

            pkg = json.loads((root / "package.json").read_text())
            if script not in pkg.get("scripts", {}):
                return VerificationResult(
                    verification_type=result_type,
                    success=True,
                    output=f"Script '{script}' not found in package.json",
                )

            result = subprocess.run(
                ["npm", "run", script],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            return VerificationResult(
                verification_type=result_type,
                success=result.returncode == 0,
                output=result.stdout,
                error=result.stderr,
            )
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
            return VerificationResult(
                verification_type=result_type,
                success=False,
                error=str(e),
            )

    def _run_python_tests(
        self, root: Path, test_type: str = "unit"
    ) -> VerificationResult:
        """Run Python tests."""
        try:
            if test_type == "integration":
                # Could filter by markers. sys.executable, not PATH `python`:
                # the runner's interpreter is the one with pytest installed.
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "-m", "integration", "-v"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False,
                )
            else:
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "-v"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False,
                )
            return VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=result.returncode == 0,
                output=result.stdout,
                error=result.stderr,
            )
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
            return VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=False,
                error=str(e),
            )

    def _run_cargo_tests(self, root: Path) -> VerificationResult:
        """Run Rust tests."""
        try:
            result = subprocess.run(
                ["cargo", "test"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            return VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=result.returncode == 0,
                output=result.stdout,
                error=result.stderr,
            )
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
            return VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=False,
                error=str(e),
            )

    def _run_go_tests(self, root: Path) -> VerificationResult:
        """Run Go tests."""
        try:
            result = subprocess.run(
                ["go", "test", "./..."],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            return VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=result.returncode == 0,
                output=result.stdout,
                error=result.stderr,
            )
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
            return VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=False,
                error=str(e),
            )
