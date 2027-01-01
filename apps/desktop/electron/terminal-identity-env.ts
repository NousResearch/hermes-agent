// The env vars that name the terminal (or multiplexer pane) a process was started from. A shell
// opened in the embedded pane runs in neither, so it must not inherit them: programs would send
// that terminal's image protocol and `tmux` would refuse to nest. VSCODE_GIT_* stays: an
// inherited GIT_ASKPASS needs it. Exact names only: ZELLIJ_CONFIG_DIR and the like are user settings.
// The Webapp's shells take the same list from hermes_cli/web_host_terminal.py.
const IDENTITY_NAMES = [
  'ALACRITTY_LOG',
  'ALACRITTY_SOCKET',
  'ALACRITTY_WINDOW_ID',
  'GHOSTTY_BIN_DIR',
  'GHOSTTY_RESOURCES_DIR',
  'GHOSTTY_SHELL_FEATURES',
  'ITERM_PROFILE',
  'ITERM_SESSION_ID',
  'KITTY_INSTALLATION_DIR',
  'KITTY_LISTEN_ON',
  'KITTY_PID',
  'KITTY_PUBLIC_KEY',
  'KITTY_WINDOW_ID',
  'KONSOLE_DBUS_SERVICE',
  'KONSOLE_DBUS_SESSION',
  'KONSOLE_DBUS_WINDOW',
  'KONSOLE_VERSION',
  'LC_TERMINAL',
  'LC_TERMINAL_VERSION',
  'STY',
  'TERM_PROGRAM',
  'TERM_PROGRAM_VERSION',
  'TERM_SESSION_ID',
  'TMUX',
  'TMUX_PANE',
  'VSCODE_INJECTION',
  'VSCODE_NONCE',
  'VSCODE_SHELL_INTEGRATION',
  'VTE_VERSION',
  'WARP_IS_LOCAL_SHELL_SESSION',
  'WEZTERM_EXECUTABLE',
  'WEZTERM_EXECUTABLE_DIR',
  'WEZTERM_PANE',
  'WEZTERM_UNIX_SOCKET',
  'WT_PROFILE_ID',
  'WT_SESSION',
  'XTERM_VERSION',
  'ZED_TERM',
  'ZELLIJ',
  'ZELLIJ_PANE_ID',
  'ZELLIJ_SESSION_NAME'
]

export function stripTerminalIdentity(env: NodeJS.ProcessEnv): void {
  for (const name of IDENTITY_NAMES) {
    delete env[name]
  }
}
