"""``just desktop-rig <command>``: Desktop before/after rigs with warm caches.

Modules:
  paths          durable cache (``<hermes home>/cache/desktop-rig``) and per-run scratch dirs
  procs          spawn with a record, root-first stop, run-tagged sweep, port allocation
  trees          refs -> reusable detached worktrees; activation, node deps, Electron bundle
  seed           fake homes: fake model config, machines pre-saved as connections
  rig            up / down / status / gc
  cdp            the scenario API (``Leg``) over one CDP page session
  shoot          run a scenario file against every leg
  publish        gist upload, raw-URL check, main|head table, PR body edit
  fake_provider  spend-free OpenAI-compatible model server (run as a script)

Guide: apps/docs/content/en/developer-guide/desktop-rig.md.
"""
