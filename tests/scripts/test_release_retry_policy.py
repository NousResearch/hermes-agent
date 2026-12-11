"""A failed Stable Release attempt retries only when every root-cause failure is retryable.

``retry_policy.classify_attempt`` reads the latest attempt's jobs against the checkout's
workflow graph: cascading aggregators and summary gates are traced back to the failure that
turned them red, flaky E2E suites retry, and any other job retries only on positive
evidence of an infra, runner, timeout or transient network fault.
"""
import subprocess

import pytest


def _failed_job(name, *, job_id=100, conclusion="failure", step_name="Run checks", steps=None):
    if steps is None:
        steps = [
            {"name": "Set up job", "status": "completed", "conclusion": "success",
             "started_at": "2026-10-21T10:00:00Z", "completed_at": "2026-10-21T10:00:05Z"},
            {"name": step_name, "status": "completed", "conclusion": "failure",
             "started_at": "2026-10-21T10:01:00Z", "completed_at": "2026-10-21T10:05:00Z"},
            {"name": "Complete job", "status": "completed", "conclusion": "success",
             "started_at": "2026-10-21T10:05:01Z", "completed_at": "2026-10-21T10:05:03Z"},
        ]
    return {"id": job_id, "name": name, "status": "completed", "conclusion": conclusion, "steps": steps}


def _summary_gates_failed():
    return [
        _failed_job("All release acceptance checks pass", job_id=9901, step_name="Run gate"),
        _failed_job("All artifact publication succeeded", job_id=9902, step_name="Run gate"),
        _failed_job("Stable release is green", job_id=9903, step_name="Run gate"),
    ]


def test_flaky_retry_table_only_names_real_e2e_jobs_and_excludes_deterministic_checks():
    from scripts.releases import retry_policy, workflow_jobs

    reachable = workflow_jobs.reachable_jobs()
    assert retry_policy.FLAKY_RETRY_JOBS <= reachable
    deterministic_samples = {
        ("js-tests.yml", "check"),
        ("lint.yml", "lint"),
        ("repo-guards.yml", "guards"),
        ("tests.yml", "test"),
        ("tests.yml", "e2e-upgrade-plan"),
        ("tests-os.yml", "os-tests"),
        ("tests-os.yml", "os-tests-win-arm64"),
        ("rust-tests.yml", "bootstrap-installer"),
        ("catalog-tests.yml", "catalog-tests"),
        ("docs-site-checks.yml", "docs-site-checks"),
        ("remote-backends.yml", "real-backends"),
        ("bootstrap-installer.yml", "posix"),
        ("bootstrap-installer.yml", "windows"),
        ("nix.yml", "flake-check"),
        ("nix.yml", "pnpm-deps-hash"),
        ("pm-bundle.yml", "bundle"),
        ("termux-verify.yml", "contracts"),
        ("docker.yml", "build"),
        ("desktop-bundled-release.yml", "build-win32-x64-release"),
        ("desktop-release-win32-bundle.yml", "assemble-win32-bundle"),
        ("desktop-release-publish.yml", "stable-publish"),
        ("install-e2e.yml", "generate-matrix"),
        ("stable-release.yml", "bootstrap-version"),
        ("stable-release.yml", "admit"),
        ("ci.yaml", "detect"),
    }
    assert retry_policy.FLAKY_RETRY_JOBS.isdisjoint(deterministic_samples)


@pytest.mark.parametrize("job_name,aggregator", [
    ("Full CI pipeline / JS & TS checks / JS & TS checks (2/2)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python lints / Python lints", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Repository guards / Repository guards", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python tests / Run tests (3/6)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / macOS-only tests", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / Windows-only tests (arm64)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Rust tests / cargo test (bootstrap installer)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Catalog tests / Catalog tests", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Docs Site / docs-site-checks", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python tests / e2e-upgrade-plan", "Full CI pipeline / All required checks pass (v2)"),
    ("Install and update E2E / Expand combinations", "Install and update E2E / Source matrix gate"),
    ("Build signed release candidates (win32-x64) / bundled win32-x64",
     "Build signed release candidates (win32-x64) / Stable bundle phase completed"),
    ("Docker build and tests / Build and test image (slim/amd64)",
     "Docker build and tests / Docker phase requirements met"),
    ("nix / nix flake check", None),
    ("pm-bundle / bundle linux-x64", None),
    ("Bootstrap installer release identity", None),
    ("Unrecognized custom check job", None),
])
def test_deterministic_checks_and_builds_burn_immediately_without_transient_evidence(job_name, aggregator):
    from scripts.releases import retry_policy

    jobs = [_failed_job(job_name, job_id=10), *_summary_gates_failed()]
    if aggregator is not None:
        jobs.append(_failed_job(aggregator, job_id=11))
    decision = retry_policy.classify_attempt(
        jobs,
        run_conclusion="failure",
        read_log=lambda _job_id: "AssertionError: deterministic regression\n",
    )
    assert not decision.retryable
    assert [item.name for item in decision.non_retryable] == [job_name]
    assert decision.non_retryable[0].kind is retry_policy.FailureKind.DETERMINISTIC
    assert job_name in decision.reason


@pytest.mark.parametrize("job_name,extra_aggregator", [
    ("Full CI pipeline / Python tests / e2e", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python tests / e2e-upgrade (core)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / Windows E2E (real processes)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / Windows install + update E2E / "
     "Windows install.ps1 + hermes update E2E (01-install)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Desktop core E2E / Desktop core E2E (Linux, 2/4)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Desktop update E2E / Desktop install/update E2E (Linux, source)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("windows-live / venv-holder live E2E (windows-latest)", None),
    ("Install and update E2E / linux: installer-script -> hermes-update (v1.0.0 -> HEAD) / install & update",
     "Install and update E2E / Source matrix gate"),
    ("Install and update E2E / windows: installer-script -> hermes-update (v1.0.0 -> HEAD) / e2e",
     "Install and update E2E / Source matrix gate"),
    ("Install and update E2E / macos: dmg -> open-app-update (v1.0.0 -> HEAD) / Hermes-Setup.dmg",
     "Install and update E2E / Source matrix gate"),
    ("Windows signed-package acceptance (x64, https://hermes-assets.nousresearch.com/releases/tag/rc.2-... / "
     "Windows packaged bundle (open-app-update)", None),
    ("macOS arm64 signed-package acceptance (arm64, https://hermes-assets.nousresearch.com/releases/tag/rc.2-... / "
     "macOS packaged bundle (open-app-update)", None),
    ("Smoke Windows arm64 MSIX / Windows install and chat", "Stage verified stable candidate artifacts"),
    ("Smoke macOS arm64 dmg/zip (dmg) / macOS install and chat", "Stage verified stable candidate artifacts"),
])
def test_flaky_e2e_and_smoke_jobs_retry_without_reading_logs(job_name, extra_aggregator):
    from scripts.releases import retry_policy

    jobs = [_failed_job(job_name, job_id=20), *_summary_gates_failed()]
    if extra_aggregator is not None:
        jobs.append(_failed_job(extra_aggregator, job_id=21))

    def forbid_log(_job_id):
        raise AssertionError("flaky E2E jobs do not need a log fetch")

    decision = retry_policy.classify_attempt(jobs, run_conclusion="failure", read_log=forbid_log)
    assert decision.retryable
    assert len(decision.failures) == 1
    assert decision.failures[0].name == job_name
    assert decision.failures[0].kind is retry_policy.FailureKind.FLAKY_E2E


def test_infra_and_transient_faults_make_deterministic_jobs_retryable(capsys):
    from scripts.releases import retry_policy

    js_name = "Full CI pipeline / JS & TS checks / JS & TS checks (2/2)"
    no_log = lambda _job_id: (_ for _ in ()).throw(AssertionError("unexpected log read"))

    # 1. Job timed_out or cancelled -> retryable without reading logs.
    for conclusion in ("timed_out", "cancelled"):
        decision = retry_policy.classify_attempt(
            [_failed_job(js_name, conclusion=conclusion), *_summary_gates_failed()],
            read_log=no_log,
        )
        assert decision.retryable and decision.failures[0].kind is retry_policy.FailureKind.INFRA_TIMEOUT

    # 2. Runner crash: empty steps, no failed step, or only runner lifecycle step failed.
    for steps in (
        [],
        [{"name": "Set up job", "conclusion": "success"}, {"name": "Run all workspace checks", "conclusion": None}],
        [{"name": "Set up job", "conclusion": "failure"}],
    ):
        decision = retry_policy.classify_attempt(
            [_failed_job(js_name, steps=steps), *_summary_gates_failed()],
            read_log=no_log,
        )
        assert decision.retryable and decision.failures[0].kind is retry_policy.FailureKind.INFRA_RUNNER

    # 3. Transient network/service fault or runner shutdown in failed step's log -> retryable.
    for sample in (
        "ERR_PNPM_META_FETCH_FAIL GET https://registry.npmjs.org/foo: 502 Bad Gateway",
        "fatal: RPC failed; curl 56 Recv failure: Connection reset by peer",
        "##[error]The runner has received a shutdown signal.",
    ):
        decision = retry_policy.classify_attempt(
            [_failed_job(js_name, job_id=77), *_summary_gates_failed()],
            read_log=lambda _id, text=sample: f"2026-10-21T10:02:00.0000000Z {text}\n",
        )
        assert decision.retryable and decision.failures[0].kind is retry_policy.FailureKind.TRANSIENT_LOG, sample

    # 4. A line announcing a retry does not turn a deterministic failure into a transient one.
    decision = retry_policy.classify_attempt(
        [_failed_job(js_name, job_id=78), *_summary_gates_failed()],
        read_log=lambda _id: (
            "2026-10-21T10:02:00.0000000Z Warning: 502 Bad Gateway, retrying in 5s\n"
            "2026-10-21T10:03:00.0000000Z TypeError: broken assertion\n"
        ),
    )
    assert not decision.retryable

    # 5. Unavailable log warns and fails closed to deterministic instead of crashing.
    def fail_log(_argv):
        raise subprocess.CalledProcessError(1, ["gh", "api"])

    assert retry_policy.read_job_log("example/project", 79, fail_log, sleep=lambda _: None) is None
    assert "::warning::could not read log for job 79" in capsys.readouterr().err


def test_failed_step_that_logged_nothing_gets_no_transient_evidence_from_other_steps():
    from scripts.releases import retry_policy

    js_name = "Full CI pipeline / JS & TS checks / JS & TS checks (2/2)"
    # A 502 the setup step recovered from; the failing step (10:01-10:05) printed nothing.
    setup_502 = "2026-10-21T10:00:03.0000000Z Warning: 502 Bad Gateway while restoring cache\n"
    decision = retry_policy.classify_attempt(
        [_failed_job(js_name, job_id=80), *_summary_gates_failed()], read_log=lambda _id: setup_502,
    )
    assert not decision.retryable
    assert decision.non_retryable[0].kind is retry_policy.FailureKind.DETERMINISTIC

    # A log that cannot be scoped to the failed step (no line timestamps, or no step timings)
    # shows nothing about that step either.
    untimed_steps = [{"name": "Run checks", "status": "completed", "conclusion": "failure"}]
    for job, log in (
        (_failed_job(js_name, job_id=81), "Warning: 502 Bad Gateway while restoring cache\n"),
        (_failed_job(js_name, job_id=82, steps=untimed_steps), setup_502),
    ):
        unscoped = retry_policy.classify_attempt([job, *_summary_gates_failed()], read_log=lambda _id, text=log: text)
        assert not unscoped.retryable
        assert unscoped.non_retryable[0].kind is retry_policy.FailureKind.DETERMINISTIC

    # The failing step's own transient line is still evidence.
    in_step = retry_policy.classify_attempt(
        [_failed_job(js_name, job_id=83), *_summary_gates_failed()],
        read_log=lambda _id: setup_502 + "2026-10-21T10:02:00.0000000Z Error: 502 Bad Gateway fetching registry\n",
    )
    assert in_step.retryable and in_step.failures[0].kind is retry_policy.FailureKind.TRANSIENT_LOG


def test_an_advisory_failure_alone_is_no_root_failure():
    from scripts.releases import retry_policy

    advisory = _failed_job("Purge CDN77 for the files this release updated", job_id=5)
    decision = retry_policy.classify_attempt(
        [advisory], read_log=lambda _id: (_ for _ in ()).throw(AssertionError("advisory job should not read logs")),
    )
    assert decision.retryable and decision.failures == ()


def test_mixed_flaky_and_deterministic_failures_burn_immediately_while_advisory_jobs_do_not():
    from scripts.releases import retry_policy

    e2e_job = _failed_job("Full CI pipeline / Python tests / e2e", job_id=1)
    lint_job = _failed_job("Full CI pipeline / Python lints / Python lints", job_id=2)
    build_job = _failed_job("Build signed release candidates (win32-x64) / bundled win32-x64", job_id=3)
    advisory_job = _failed_job("Purge CDN77 for the files this release updated", job_id=4)

    mixed = retry_policy.classify_attempt(
        [e2e_job, lint_job, *_summary_gates_failed()],
        read_log=lambda _id: "ruff check failed: F841 unused variable\n",
    )
    assert not mixed.retryable
    assert [item.name for item in mixed.non_retryable] == [lint_job["name"]]
    assert lint_job["name"] in mixed.reason and e2e_job["name"] not in mixed.reason

    transient_build = retry_policy.classify_attempt(
        [e2e_job, build_job, *_summary_gates_failed()],
        read_log=lambda _id: "2026-10-21T10:02:00Z HTTP 503 Service Unavailable from R2\n",
    )
    assert transient_build.retryable

    with_advisory = retry_policy.classify_attempt(
        [e2e_job, advisory_job, *_summary_gates_failed()],
        read_log=lambda _id: (_ for _ in ()).throw(AssertionError("advisory job should not read logs")),
    )
    assert with_advisory.retryable


def test_standalone_aggregator_and_gate_failures_are_judged_directly():
    from scripts.releases import retry_policy

    install_e2e = _failed_job(
        "Install and update E2E / windows: installer-script -> hermes-update (v1.0.0 -> HEAD) / e2e", job_id=10,
    )
    manifest = _failed_job("Stage verified stable candidate artifacts", job_id=11)
    burned = retry_policy.classify_attempt(
        [install_e2e, manifest, *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Candidate manifest targets differ from claim\n",
    )
    assert not burned.retryable
    assert [item.name for item in burned.non_retryable] == ["Stage verified stable candidate artifacts"]

    transient_manifest = retry_policy.classify_attempt(
        [install_e2e, manifest, *_summary_gates_failed()],
        read_log=lambda _id: "2026-10-21T10:02:00Z HTTP error 502 Bad Gateway\n",
    )
    assert transient_manifest.retryable

    only_complete = [_failed_job("Stable release is green", job_id=12)]
    assert not retry_policy.classify_attempt(
        only_complete, read_log=lambda _id: "ValueError: Candidate manifest digest mismatch\n",
    ).retryable
    assert retry_policy.classify_attempt(
        only_complete, read_log=lambda _id: "2026-10-21T10:02:00Z 504 Gateway Timeout\n",
    ).retryable


def test_cascading_aggregator_chains_do_not_burn_when_upstream_gate_timed_out():
    """Two-gate and transitive chains: a timeout in an upstream aggregator or prerequisite
    explains downstream ``candidate-manifest`` / phase-gate failures so the attempt retries."""
    from scripts.releases import retry_policy

    phase_gate = "Build signed release candidates (darwin-arm64) / Stable bundle phase completed"
    build_result = "Build signed release candidates (darwin-arm64) / bundled darwin-arm64 result"
    manifest = "Stage verified stable candidate artifacts"
    archive_inputs = "Archive pinned PM inputs"

    # 1. Two-gate chain: candidate phase gate times out after build jobs passed, causing
    #    candidate-manifest to fail require_success. Only the timeout is root -> retryable.
    two_gate = retry_policy.classify_attempt(
        [_failed_job(phase_gate, job_id=20, conclusion="timed_out"),
         _failed_job(manifest, job_id=21, step_name="Stage verified stable candidate artifacts"),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Release blocked: candidates-darwin-arm64=failure\n",
    )
    assert two_gate.retryable
    assert [(item.name, item.kind) for item in two_gate.failures] == [
        (phase_gate, retry_policy.FailureKind.INFRA_TIMEOUT),
    ]

    # 2. Three-gate chain: intra-workflow result aggregator times out -> phase gate fails ->
    #    candidate-manifest fails. Only the upstream result aggregator timeout is root.
    three_gate = retry_policy.classify_attempt(
        [_failed_job(build_result, job_id=22, conclusion="timed_out"),
         _failed_job(phase_gate, job_id=23),
         _failed_job(manifest, job_id=24),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Release blocked\n",
    )
    assert three_gate.retryable
    assert [(item.name, item.kind) for item in three_gate.failures] == [
        (build_result, retry_policy.FailureKind.INFRA_TIMEOUT),
    ]

    # 3. Transitive skip cascade: archive-inputs times out -> candidates-* skip ->
    #    candidate-manifest fails require_success. Only archive-inputs timeout is root.
    transitive_skip = retry_policy.classify_attempt(
        [_failed_job(archive_inputs, job_id=25, conclusion="timed_out"),
         _failed_job(manifest, job_id=26),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Release blocked: candidates-darwin-arm64=skipped\n",
    )
    assert transitive_skip.retryable
    assert [(item.name, item.kind) for item in transitive_skip.failures] == [
        (archive_inputs, retry_policy.FailureKind.INFRA_TIMEOUT),
    ]

    # 4. Deterministic failure in the upstream phase gate still burns and blames only that gate.
    deterministic_gate = retry_policy.classify_attempt(
        [_failed_job(phase_gate, job_id=27),
         _failed_job(manifest, job_id=28),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: missing expected handoff receipt\n",
    )
    assert not deterministic_gate.retryable
    assert [item.name for item in deterministic_gate.non_retryable] == [phase_gate]


def test_nested_gate_is_explained_only_by_a_failure_it_waits_on():
    from scripts.releases import retry_policy

    gate = _failed_job("Install and update E2E / Source matrix gate", job_id=71)
    # Upload leg player has no needs: edge to the source gate (review by @unsupportedpastels).
    player = _failed_job("Install and update E2E / Upload leg player", job_id=70, conclusion="timed_out")
    decision = retry_policy.classify_attempt([player, gate], read_log=lambda _id: "ValueError: no source legs\n")
    assert [item.name for item in decision.non_retryable] == [gate["name"]]

    # A source leg it does wait on (through the expression-named linux call) still explains it.
    leg = _failed_job("Install and update E2E / linux: installer-script -> hermes-update (v1.0.0 -> HEAD) / "
                      "install & update", job_id=72, conclusion="timed_out")
    retried = retry_policy.classify_attempt([leg, gate], read_log=lambda _id: "ValueError: no source legs\n")
    assert retried.retryable, retried.reason
    assert [item.name for item in retried.failures] == [leg["name"]]

    # Each caller runs its own copy of a reusable workflow: a win32-x64 timeout does not explain
    # the darwin-arm64 call's phase gate.
    x64_result = _failed_job("Build signed release candidates (win32-x64) / bundled win32-x64 result",
                             job_id=73, conclusion="cancelled")
    darwin_phase = _failed_job("Build signed release candidates (darwin-arm64) / Stable bundle phase completed",
                               job_id=74, step_name="Require every phase job")
    burned = retry_policy.classify_attempt([x64_result, darwin_phase], read_log=lambda _id: "ValueError: phase\n")
    assert [item.name for item in burned.non_retryable] == [darwin_phase["name"]]


def test_summary_gate_failing_beside_a_failure_it_does_not_wait_on_is_judged():
    from scripts.releases import retry_policy

    # Docker publication times out; acceptance, which does not wait on it, fails on its own.
    docker_publish = _failed_job("Publish tested Docker image / Publish tested Docker image (slim/amd64)",
                                 job_id=40, conclusion="cancelled")
    acceptance = _failed_job("All release acceptance checks pass", job_id=41, step_name="Run gate")
    publication = _failed_job("All artifact publication succeeded", job_id=42, step_name="Run gate")
    complete = _failed_job("Stable release is green", job_id=43, step_name="Run gate")
    deterministic_log = lambda _id: "ValueError: candidate manifest digest mismatch\n"

    burned = retry_policy.classify_attempt(
        [docker_publish, acceptance, publication, complete], read_log=deterministic_log,
    )
    assert not burned.retryable
    assert [item.name for item in burned.non_retryable] == [acceptance["name"]]

    # The timeout alone fails only the gates that wait on it, so the attempt still retries.
    retried = retry_policy.classify_attempt([docker_publish, publication, complete], read_log=deterministic_log)
    assert retried.retryable, retried.reason
    assert [item.name for item in retried.failures] == [docker_publish["name"]]

    # A waived leg excuses the matrix gate it turned red, and that gate does not explain acceptance.
    leg = "Install and update E2E / windows: installer-script -> hermes-update (v0.22.0 -> HEAD) / e2e"
    source_legs = [
        {"id": 50 + index, "name": f"Install and update E2E / {os_name}: installer-script -> installer-script "
                                   f"(v0.22.0 -> HEAD) / {job}", "conclusion": "success"}
        for index, (os_name, job) in enumerate((("linux", "install & update"), ("macos", "install & update"),
                                                ("windows", "e2e")))
    ]
    waived = retry_policy.classify_attempt(
        [_failed_job(leg, job_id=44), _failed_job("Install and update E2E / Source matrix gate", job_id=45),
         *source_legs, acceptance, complete],
        read_log=deterministic_log,
        waivers=[{"runId": 77, "jobs": {"install-e2e": [leg]}}],
        run_id=77,
    )
    assert not waived.retryable
    assert [item.name for item in waived.non_retryable] == [acceptance["name"]]


def test_unresolved_failure_explains_only_the_gates_that_wait_on_its_caller():
    from scripts.releases import retry_policy

    acceptance = _failed_job("All release acceptance checks pass", job_id=61, step_name="Run gate")
    complete = _failed_job("Stable release is green", job_id=62, step_name="Run gate")
    deterministic_log = lambda _id: "ValueError: candidate manifest digest mismatch\n"

    # A Docker publish job this checkout's workflows don't name (renamed since the claimed
    # commit) still runs under publish-docker, which acceptance does not wait on.
    renamed = _failed_job("Publish tested Docker image / Renamed publish job (slim/amd64)",
                          job_id=60, conclusion="cancelled")
    burned = retry_policy.classify_attempt([renamed, acceptance, complete], read_log=deterministic_log)
    assert not burned.retryable
    assert [item.name for item in burned.non_retryable] == [acceptance["name"]]

    # A job no top-level caller owns cannot be placed, so it may be what acceptance waited on.
    unknown = _failed_job("Unrecognized custom check job", job_id=63, conclusion="cancelled")
    retried = retry_policy.classify_attempt([unknown, acceptance, complete], read_log=deterministic_log)
    assert retried.retryable, retried.reason
    assert [item.name for item in retried.failures] == [unknown["name"]]
