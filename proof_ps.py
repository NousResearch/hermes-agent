"""origin/main quoting vs. all-quotes quoting, against the real PowerShell parsers."""
import base64, os, re, subprocess, sys, tempfile
from pathlib import Path
from agent.turn_failure_copy import powershell_command_line

root = Path(tempfile.mkdtemp())
main_quote = lambda v: "'" + str(v).replace("'", "''") + "'"            # psLiteral / _ps_single_quote on main
head_quote = lambda v: "'" + re.sub("(['\u2018\u2019\u201a\u201b])", r"\1\1", str(v)) + "'"
for exe in ("powershell.exe", "pwsh.exe"):
    for name in ("plain", "O'Brien", "Anna\u2019s files", "\u2018x\u201b\u201a", "a\u2019;Write-Output INJECTED;\u2019b"):
        d = root / name
        d.mkdir(exist_ok=True)
        for label, q in (("main", main_quote), ("head", head_quote)):
            script = f"[Console]::OutputEncoding=[Text.Encoding]::UTF8;if(Test-Path -LiteralPath {q(d)} -PathType Container){{Set-Location -LiteralPath {q(d)}}};(Get-Location).Path"
            enc = base64.b64encode(script.encode("utf-16-le")).decode()
            r = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], capture_output=True, encoding="utf-8", errors="replace", cwd="C:\\")
            ok = r.stdout.strip() == str(d)
            print(f"{exe:15} {label} {ascii(name):45} ok={ok} rc={r.returncode} out={ascii(r.stdout.strip()[-60:])} err={ascii(' '.join(r.stderr.split())[:110])}")
print("powershell_command_line on main:", ascii(powershell_command_line([str(root / "Anna\u2019s files" / "hermes.exe"), "login"])))
