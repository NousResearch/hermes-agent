"""What a machine is, in the few facts the agent routes work by: OS, architecture, CPU, cores, memory,
GPUs, host, user and home, plus the user's own description.

One shape serves saved SSH machines (measured over SSH by ``hermes machines add|test``, kept in
``hermes_cli.machine_notes``), the user's computer (declared by the Desktop app as ``hardware``) and this
host. OS versions, installed tools and live load are deliberately absent: they are not needed to pick a
machine, and a changing value would rebuild cached prompts.
"""
from __future__ import annotations

import functools
import platform
import re
import subprocess
import sys
from typing import Any, Mapping, Optional

DESCRIPTION_MAX = 200
_TEXT_MAX = 128
_GPUS_MAX = 16
_TEXT_FIELDS = ("os", "arch", "hostname", "username", "home", "cpu")
_COUNT_FIELDS = ("cores", "memory_gb")
_BLANKS = re.compile(r"[\s\x00-\x1f\x7f]+")
_OS_NAMES = {"linux": "Linux", "darwin": "macOS", "macos": "macOS", "windows": "Windows", "win32": "Windows"}
_ARCH_NAMES = {"aarch64": "arm64", "x86_64": "x64", "amd64": "x64"}
_MARK = "HERMES_FACT "

# Runs under ``sh`` on the machine. A probe that is missing or fails prints nothing: a fact is left out,
# never guessed. ``nvidia-smi`` reports failures on stdout, so its text counts only on success.
# ``@CGROUP@`` is the cgroup mount: inside a container /proc/meminfo and nproc report the host, the
# memory.max/cpu.max limits on the process's cgroup and its ancestors are what the machine grants.
_FACTS_SH_TEMPLATE = r"""
p() { printf "HERMES_FACT %s=%s\n" "$1" "$2"; }
p username "$(id -un)"; p home "$HOME"
if [ "$(uname -s)" = Darwin ]; then
  cpu=$(sysctl -n machdep.cpu.brand_string); p cpu "$cpu"
  p cores "$(sysctl -n hw.logicalcpu)"; p memory_kb "$(($(sysctl -n hw.memsize) / 1024))"
  [ "$(uname -m)" = arm64 ] && p gpu "$cpu GPU, shared"
else
  cpu=$(sed -n "s/^model name[^:]*: *//p" /proc/cpuinfo | sed -n 1p)
  [ -n "$cpu" ] || cpu=$(LC_ALL=C lscpu | sed -n "s/^Model name: *//p" | paste -sd / -)
  p cpu "$cpu"
  mem=$(sed -n "s/^MemTotal: *\([0-9]*\).*/\1/p" /proc/meminfo); mem=${mem:-0}; cores=$(nproc)
  cg=$(sed -n "s/^0:://p" @SELF_CGROUP@); cg=${cg#/}
  while :; do
    dir=@CGROUP@${cg:+/$cg}
    for f in "$dir/memory.max" @CGROUP@/memory/memory.limit_in_bytes; do
      [ -r "$f" ] || continue
      read -r limit < "$f" || continue
      case "$limit" in ''|*[!0-9]*) continue;; esac
      [ "$limit" -gt 0 ] && [ "$limit" -lt $((mem * 1024)) ] && mem=$((limit / 1024))
    done
    if [ -r "$dir/cpu.max" ] && read -r quota period < "$dir/cpu.max"; then
      case "$quota:$period" in *[!0-9:]*|:*) ;; *)
        [ "$quota" -gt 0 ] && [ "$period" -gt 0 ] && c=$(( (quota + period - 1) / period ))
        [ "${c:-0}" -gt 0 ] && [ "$c" -lt "$cores" ] && cores=$c;;
      esac
    fi
    [ -z "$cg" ] && break
    case "$cg" in */*) cg=${cg%/*};; *) cg="";; esac
  done
  p cores "$cores"; p memory_kb "$mem"
  limit=$(command -v timeout >/dev/null && echo "timeout 5")
  if gpus=$($limit nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits); then
    echo "$gpus" | while IFS= read -r gpu; do p gpu "$gpu"; done
  fi
  for card in /sys/class/drm/card[0-9]*/device; do
    [ "$(cat "$card/vendor")" = 0x1002 ] && p gpu "AMD GPU, $(($(cat "$card/mem_info_vram_total") / 1048576))"
  done
fi
"""


def _facts_sh(cgroup_root: str = "/sys/fs/cgroup", self_cgroup: str = "/proc/self/cgroup") -> str:
    """The probe script for ``sh``; *cgroup_root* and *self_cgroup* are the mount and membership
    file the cgroup limits are read from."""
    return _FACTS_SH_TEMPLATE.replace("@CGROUP@", cgroup_root).replace("@SELF_CGROUP@", self_cgroup)


def clean_text(value: Any, limit: int = _TEXT_MAX) -> str:
    """*value* on one line: it is quoted in the system prompt, where a line break would start a new one."""
    return _BLANKS.sub(" ", value).strip()[:limit].strip() if isinstance(value, str) else ""


def normalize_description(value: Any) -> str:
    return clean_text(value, DESCRIPTION_MAX)


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 2**31 else 0


def normalize_facts(raw: Any) -> dict[str, Any]:
    """The known facts in *raw*, cleaned; unknown keys and unusable values are left out."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {name: text for name in _TEXT_FIELDS if (text := clean_text(raw.get(name)))}
    out.update({name: count for name in _COUNT_FIELDS if (count := _count(raw.get(name)))})
    gpus = raw.get("gpus")
    if isinstance(gpus, (list, tuple)) and (names := [text for gpu in gpus[:_GPUS_MAX] if (text := clean_text(gpu))]):
        out["gpus"] = names
    return out


def facts_probe_command() -> str:
    """The remote command that prints the ``HERMES_FACT`` lines; it never fails the command it follows."""
    from hermes_cli.gateway_connections_ssh_transport import login_shell_quote

    return f"sh -c {login_shell_quote(_facts_sh())} 2>/dev/null || true"


def split_probe_output(stdout: str) -> tuple[list[str], list[str]]:
    """``(other lines, fact lines)`` of a probe's output."""
    lines = [line.strip() for line in stdout.splitlines()]
    return ([line for line in lines if not line.startswith(_MARK)],
            [line[len(_MARK):] for line in lines if line.startswith(_MARK)])


def _gpu_text(raw: str) -> str:
    """``NVIDIA GeForce RTX 4090, 24564`` (MiB) as ``NVIDIA GeForce RTX 4090 (24 GB)``. A GPU without memory
    of its own (Apple silicon, NVIDIA Spark: ``[N/A]``) uses the machine's."""
    name, _, memory = raw.rpartition(", ")
    if not name:
        return raw
    return f"{name} ({round(int(memory) / 1024)} GB)" if memory.isdigit() else f"{name} (shared memory)"


def parse_facts(uname_s: str, uname_m: str, hostname: str, fact_lines: list[str]) -> dict[str, Any]:
    raw: dict[str, Any] = {"os": os_name(uname_s), "arch": _ARCH_NAMES.get(uname_m, uname_m), "hostname": hostname}
    gpus = []
    for line in fact_lines:
        key, _, value = line.partition("=")
        if key == "gpu":
            gpus.append(_gpu_text(value))
        elif key == "memory_kb":
            raw["memory_gb"] = round(int(value) / 2**20) if value.isdigit() else 0
        else:
            raw[key] = int(value) if key == "cores" and value.isdigit() else value
    return normalize_facts({**raw, "gpus": gpus})


def os_name(raw: str) -> str:
    """``Linux`` / ``macOS`` / ``Windows`` for ``uname -s``, ``sys.platform`` or the Desktop's ``os``."""
    key = (raw or "").strip().lower()
    return "Windows" if key.startswith(("mingw", "msys", "cygwin")) else _OS_NAMES.get(key, raw)


@functools.cache
def this_host_facts() -> dict[str, Any]:
    """This machine, measured once per process by the probe the SSH machines get (about as long as one
    ``nvidia-smi``). Windows has no ``sh``: its registry facts, which carry no GPU memory."""
    if sys.platform != "win32":
        try:
            done = subprocess.run(["sh", "-c", f"uname -s; uname -m; hostname; {facts_probe_command()}"], check=False,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            return parse_facts(platform.system(), platform.machine(), "", [])
        (uname_s, uname_m, hostname, *_), fact_lines = split_probe_output(done.stdout + "\n\n\n")
        return parse_facts(uname_s, uname_m, hostname, fact_lines)
    from hermes_platform.host import facts as host

    ram, arch = host.ram_total_bytes(), host.native_arch()
    return normalize_facts({
        "os": "Windows", "arch": _ARCH_NAMES.get(arch, arch), "cpu": host.cpu_model(), "cores": host.cpu_count(),
        "memory_gb": round(ram / 2**30) if ram else 0, "gpus": [gpu.name for gpu in host.nvidia_gpus()],
    })


def hardware_summary(facts: Optional[Mapping[str, Any]]) -> str:
    """``Linux arm64, Cortex-X925, 20 cores, 122 GB memory, GPU: NVIDIA GB10 (shared memory)``."""
    known = normalize_facts(facts)
    gpus = known.get("gpus") or []
    counted = [f"{gpus.count(name)}x {name}" if gpus.count(name) > 1 else name for name in dict.fromkeys(gpus)]
    parts = [
        " ".join(known[name] for name in ("os", "arch") if name in known),
        known.get("cpu", ""),
        f"{known['cores']} cores" if "cores" in known else "",
        f"{known['memory_gb']} GB memory" if "memory_gb" in known else "",
        f"GPU: {' + '.join(counted)}" if counted else "",
    ]
    return ", ".join(part for part in parts if part)
