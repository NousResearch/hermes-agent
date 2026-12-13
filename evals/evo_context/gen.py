"""Public synthetic long tool-rich transcripts (no user data)."""
from __future__ import annotations
import json, random

TOOLS = ["terminal", "read_file", "search_files", "web_extract", "execute_code", "write_file", "browser_navigate", "patch"]

def transcript(n_rounds: int, seed: int, body: int = 1500) -> list[dict]:
    rng = random.Random(seed)
    msgs = [{"role": "system", "content": "You are a test agent."},
            {"role": "user", "content": "Refactor the parser module and run the tests."}]
    cid = 0
    for i in range(n_rounds):
        if i and rng.random() < 0.05:
            msgs.append({"role": "user", "content": f"Follow-up request {i}: also check file src/mod_{rng.randint(0,99)}.py"})
        k = 1 if rng.random() < 0.7 else rng.randint(2, 4)
        calls: list[dict] = []
        for _ in range(k):
            name = rng.choice(TOOLS)
            args = {"path": f"src/pkg/mod_{rng.randint(0,200)}.py", "command": f"pytest -k t{rng.randint(0,999)}"}
            calls.append({"id": f"call_{cid}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            cid += 1
        msgs.append({"role": "assistant", "content": f"Step {i}: inspecting." if rng.random() < 0.6 else "", "tool_calls": calls})
        for c in calls:
            n = rng.randint(body // 4, body * 2)
            words = " ".join(f"line{j} val={rng.randint(0, 10**6)}" for j in range(n // 16))
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": words})
    msgs.append({"role": "assistant", "content": "Done with the current pass."})
    msgs.append({"role": "user", "content": "Continue."})
    return msgs

if __name__ == "__main__":
    import sys
    json.dump({"messages": transcript(int(sys.argv[1]), int(sys.argv[2]))}, sys.stdout)
