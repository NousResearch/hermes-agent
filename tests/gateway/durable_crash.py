"""Run gateway writes in a fresh interpreter that exits without cleanup."""
import multiprocessing


def run_crashing_child(tmp_path, target, *args):
    child = multiprocessing.get_context("spawn").Process(target=target, args=(tmp_path, *args))
    child.start()
    try:
        child.join(timeout=60)
        assert child.exitcode == 73, f"{target.__name__} did not reach the crash point"
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
