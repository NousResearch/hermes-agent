# Attribution

- **Hermes Agent** (Nous Research, https://github.com/NousResearch/hermes-agent): baseline agent harness. This repository is a fork pinned at commit `d1b46d718ffe675427928eff7e5fff69bcb4519b`. Team B's runner imports `run_agent.AIAgent` from it and does not modify Hermes source.
- **NVIDIA AVO** (arXiv:2603.24517, as cited in the source project README): conceptual inspiration for Team B's evaluation-and-variation loop. This work is AVO-inspired; it is not an implementation of NVIDIA AVO and uses no NVIDIA code. B2 verifies the citation against the primary paper.
- **Team A** (Rust memory engine, Prime-inspired learning): not used by Team B.
- **/bench** uses the Python standard library only at runtime. `pytest` is used for tests.
- No other code is reused.
