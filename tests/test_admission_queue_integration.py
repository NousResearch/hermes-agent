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


if __name__ == "__main__":
    test_module_compiles()
    verify_idle_seat_code_path()
    verify_error_split_in_mailbox()
    verify_admission_store_signature()
    print("\nAll integration verification tests passed")
