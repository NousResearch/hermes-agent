"""``hermes --run-module hermes_cli.run_code CODE [ARG...]``: ``python -c`` in this installation's Python.

Windows lets other programs start a packaged app only through its ``hermes.exe`` alias, never the
Python inside it (apps/desktop/electron/local-gateway-python.ts).
"""
import sys

if __name__ == "__main__":
    code = sys.argv.pop(1)
    exec(compile(code, "<hermes>", "exec"), {"__name__": "__main__"})
