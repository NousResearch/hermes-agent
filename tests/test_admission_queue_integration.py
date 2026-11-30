"""Integration tests for offline DM queue (Part 2) and error-name split (Part 3).

Tests verify that:
- Part 2: DMs to idle seats (session_id == '') are queued instead of raising
- Part 3: Error names distinguish no_live_target (idle) from admission_conflict (rewrite)
"""
import subprocess
import sys


def test_module_compiles():
    """Verify our changes don't break module imports."""
    
    # Test bot_mode_dm syntax and imports work
    result = subprocess.run([sys.executable, "-m", "py_compile", 
                            "/home/stefan/Projects/hermes-agent/tools/bot_mode_dm.py"],
                           capture_output=True, text=True)
    assert result.returncode == 0, f"bot_mode_dm.py syntax error: {result.stderr}"
    print("✓ tools/bot_mode_dm.py compiles OK")
    
    # Test gateway module compiles  
    result = subprocess.run([sys.executable, "-m", "py_compile", 
                            "/home/stefan/Projects/hermes-agent/gateway/session_bot_mailbox.py"],
                           capture_output=True, text=True)
    assert result.returncode == 0, f"session_bot_mailbox.py syntax error: {result.stderr}"
    print("✓ gateway/session_bot_mailbox.py compiles OK")
    
    # Test admission store compiles
    result = subprocess.run([sys.executable, "-m", "py_compile", 
                            "/home/stefan/Projects/hermes-agent/persistence/sqlite/authority/_admission_store.py"],
                           capture_output=True, text=True)
    assert result.returncode == 0, f"_admission_store.py syntax error: {result.stderr}"
    print("✓ persistence/sqlite/authority/_admission_store.py compiles OK")


def verify_idle_seat_code_path():
    """Verify that the idle seat check (session_id == '') exists in bot_mode_dm."""
    
    with open("/home/stefan/Projects/hermes-agent/tools/bot_mode_dm.py", "r") as f:
        content = f.read()
    
    # Check for Part 2 logic
    assert 'owner.get("session_id") == ""' in content, \
        "Part 2: Missing idle seat check (session_id == '')"
    assert 'intent=queue' in content, \
        "Part 2: Missing intent=queue for offline queue"
    assert 'error=no_live_target' in content, \
        "Part 3: Missing no_live_target error name"
    
    print("✓ Part 2 (idle seat queuing) code path present")
    print("✓ Part 3 (no_live_target error) code path present")


def verify_error_split_in_mailbox():
    """Verify error-name split in gateway/session_bot_mailbox."""
    
    with open("/home/stefan/Projects/hermes-agent/gateway/session_bot_mailbox.py", "r") as f:
        content = f.read()
    
    # Check for no_live_target raise
    assert 'no_live_target' in content, \
        "Part 3: Missing no_live_target exception in mailbox"
    
    # Check for queued status setting  
    assert 'status = queue' in content or "status='queued'" in content, \
        "Part 2: Missing queued status assignment"
    
    print("✓ Error-name split (no_live_target) verified in mailbox")
    print("✓ Queued status handling verified in mailbox")


def verify_admission_store_signature():
    """Verify admit_session_input signature matches spec."""
    
    with open("/home/stefan/Projects/hermes-agent/persistence/sqlite/authority/_admission_store.py", "r") as f:
        content = f.read()
    
    # Check the function exists and has queue intent parameter
    assert 'def admit_session_input(' in content, \
        "Missing admit_session_input function"
    assert 'intent=' in content and 'queue' in content, \
        "admit_session_input missing queue intent parameter"
    assert 'status=queued' in content or 'status = queued' in content or "'queued'" in content, \
        "Admission store missing status=queued logic"
    
    print("✓ admit_session_input function signature verified")


def test_idle_dm_branch_executes_and_queues(tmp_path, monkeypatch):
    """FUNCTIONAL: the idle-seat branch (owner.session_id == '') actually executes.

    Regression the QA gate caught: ``_open_holder`` was a bare global in
    ``tools/bot_mode_dm.py`` (never imported), so line 612 raised ``NameError``,
    the surrounding ``except Exception`` swallowed it, and the idle DM fell
    through to the live path (``admission_conflict``). This drives the branch
    with a real store + real ``_open_holder`` and a recorded
    ``admit_session_input``, then asserts the DM is QUEUED (intent='queue').

    - Before the fix: ``_open_holder`` is undefined -> NameError -> the branch
      never reaches ``admit_session_input`` -> this test FAILS (0 calls).
    - After the fix:  the import resolves, a real StoreHolder bound to the
      profile's ``state.db`` is produced, and ``admit_session_input`` is called
      exactly once with ``intent='queue'`` -> this test PASSES.
    """
    from types import SimpleNamespace

    import hermes_cli.gateway_runtime as runtime
    import persistence.sqlite.authority._admission_store as store_mod
    import tools.bot_mode_dm as bot_mode_dm
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    # A profile store that EXISTS (so a canonical owner is found) but has no
    # "Bot Chat" session -> the seat is idle (session_id == '').
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "scratch", "cli", title="Scratch")
    db.close()

    # Canonical owner lookup succeeds (authority ready) and reports the seat idle.
    monkeypatch.setattr(
        runtime, "discover_gateway_endpoint",
        lambda home, timeout: SimpleNamespace(
            state="ready", endpoint=SimpleNamespace(instance_id="authority-idle")))

    # Record the admission call; hermetic (no network, no real store write).
    calls = []

    def fake_admit(holder, **kw):
        calls.append({"holder": holder, **kw})
        return ({"status": "queued", "intent": kw["intent"],
                 "request_id": kw["request_id"],
                 "principal_id": kw["principal_id"],
                 "session_id": kw["session_id"]}, True)

    monkeypatch.setattr(store_mod, "admit_session_input", fake_admit)

    dm = tmp_path / "dm_idle.txt"
    dm.write_text("hello idle seat", encoding="utf-8")

    record = bot_mode_dm._admit_live_dm(tmp_path, str(dm), {"id": "sender-42"})

    # The idle branch must have reached the store exactly once, as a queue.
    assert len(calls) == 1, (
        f"idle branch did not reach admit_session_input (calls={len(calls)}); "
        "likely the _open_holder NameError was swallowed and the DM fell through "
        "to the live path"
    )
    call = calls[0]
    assert call["intent"] == "queue", f"expected intent='queue', got {call['intent']!r}"
    assert call["request_id"], "admission must carry a request_id"
    assert call["payload"].get("error") == "no_live_target", (
        f"Part 3 split: idle queue payload should be no_live_target, got {call['payload']!r}"
    )

    # _open_holder must have resolved (no NameError) and produced a real
    # StoreHolder bound to the profile's state.db file (not the home directory).
    holder = call["holder"]
    assert type(holder).__name__ == "StoreHolder", f"holder is {type(holder)!r}"
    assert str(holder.db_path).endswith("state.db"), (
        f"holder must bind the state.db file, got {holder.db_path!r}"
    )

    # The branch returns the queued record, not a live-delivery failure.
    assert record.get("status") == "queued"
    assert record.get("intent") == "queue"


if __name__ == "__main__":
    test_module_compiles()
    verify_idle_seat_code_path()
    verify_error_split_in_mailbox()
    verify_admission_store_signature()
    print("\nAll integration verification tests passed")
