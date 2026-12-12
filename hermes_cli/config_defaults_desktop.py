"""Pure-data defaults for the ``desktop`` config section (Hermes Desktop / Electron).

Split out of ``config_defaults.py`` so that module stays inside its code-health line cap
(the same shape as ``config_defaults_voice.py``).
"""

DESKTOP_DEFAULTS = {
    # CSS font-family for the app's chat and UI text (e.g. "OpenDyslexic"). Layered in front
    # of the active theme's own sans stack so missing glyphs still fall through. Empty = the
    # theme's face. The terminal pane is terminal.font_family.
    "font_family": "",
    # Git repo discovery for the Projects sidebar. Empty roots are a safe
    # no-op; users must explicitly configure roots for filesystem scanning.
    # Session-derived projects remain available.
    "repo_scan_enabled": True,
    "repo_scan_roots": [],
    "repo_scan_exclude_paths": [],
    # Exact paths that must never become an AUTO project in the Projects sidebar (explicit
    # projects pointing there are still honored). Sessions whose cwd is one of these dirs
    # stay in Home — use it for a session root like "~/workspace" whose own chats you want
    # grouped under Home instead of a catch-all auto project. Descendants are unaffected.
    "no_project_dirs": [],
    # Extra Electron flags per launch, e.g. ["--ozone-platform=x11"] or GPU workarounds. List of
    # strings; a single string is shell-split.
    "electron_flags": [],
    # V8 old-space ceiling (MB) for the renderer, applied as --js-flags=--max-old-space-size=N by
    # the app itself (also for Start-menu / .desktop launches). 0 = Chromium's default limit.
    # A ceiling turns a machine-wide freeze into a bounded renderer reload (#77311).
    "renderer_max_old_space_mb": 0,
    # Linux Ozone backend, bridged to ELECTRON_OZONE_PLATFORM_HINT (explicit env wins). auto =
    # Chromium default; x11 = XWayland, for compositors that ignore always-on-top for Wayland
    # clients (e.g. COSMIC) — also puts the HUD on the solid-window input path; wayland = force
    # a native Wayland surface.
    # See #84011.
    "ozone_platform_hint": "auto",
    # Bridged to HERMES_DESKTOP_DISABLE_GPU: auto = disable GPU only on remote displays
    # (SSH/VNC/RDP); true = always software rendering (no-GPU VMs where the GPU path hangs);
    # false = always keep GPU on.
    "disable_gpu": "auto",
    # Linux keychain for token storage (Chromium --password-store). auto = detect KWallet (KDE
    # env) or any org.freedesktop.secrets provider via D-Bus;
    # gnome-libsecret|kwallet|kwallet5|kwallet6|basic force one (basic = unencrypted). Bridged
    # to HERMES_DESKTOP_PASSWORD_STORE; ignored off-Linux.
    "password_store": "auto",
    # Expose the renderer's accessibility tree to the OS (macOS/Windows) so dictation/IME tools
    # that insert text via the accessibility APIs can reach the composer (#118271, #92607).
    # False bridges to HERMES_DESKTOP_RENDERER_ACCESSIBILITY=0 and skips the tree (perf opt-out).
    "renderer_accessibility": True,
    # Linux: False preserves an existing custom XDG launcher entry; missing entries
    # are still created. True keeps the generated entry current on each launch.
    "manage_launcher_entry": True,
    # macOS only: code-signing identity (login-keychain cert; self-signed works) to re-sign
    # locally rebuilt apps so the Designated Requirement — and thus TCC grants — survives
    # updates. Empty = default ad-hoc identifier-pinned signing.
    "macos_signing_identity": "",
    # Windows only: explicit ssh client for SSH connections, the -G config probe and SSH
    # terminals, e.g. "C:\\Program Files\\Git\\usr\\bin\\ssh.exe" when the in-box OpenSSH is
    # missing or broken. Empty = System32 OpenSSH, then Git for Windows' ssh.exe, then PATH.
    # Read by the app before its first window; restart to apply. Ignored off-Windows.
    "ssh_path": "",
    # Auto-continue a turn killed by a crash: resuming re-submits the interrupted prompt if
    # fresh; a stale one just shows the recovered partial transcript.
    "auto_continue": {
        "enabled": True,
        # How recent the interruption must be to auto-continue (minutes).
        "freshness_minutes": 15,
        "max_attempts": 2,  # Crash-loop breaker: max automatic re-runs of one interrupted turn.
    },
}
