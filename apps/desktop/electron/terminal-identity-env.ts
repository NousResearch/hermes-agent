// The env vars that name the terminal (or multiplexer pane) a process was started from. A shell
// opened in the embedded pane runs in neither, so it must not inherit them: programs would send
// that terminal's image protocol and `tmux` would refuse to nest. VSCODE_GIT_* stays: an
// inherited GIT_ASKPASS needs it.
// The Webapp's shells take the same list from hermes_cli/web_host_terminal.py.
const IDENTITY_NAMES = new Set([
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
  'WT_PROFILE_ID',
  'WT_SESSION'
])

const IDENTITY_PREFIXES = ['ALACRITTY_', 'GHOSTTY_', 'ITERM_', 'KITTY_', 'KONSOLE_', 'WARP_', 'WEZTERM_', 'ZELLIJ']

export function stripTerminalIdentity(env: NodeJS.ProcessEnv): void {
  for (const key of Object.keys(env)) {
    if (IDENTITY_NAMES.has(key) || IDENTITY_PREFIXES.some(prefix => key.startsWith(prefix))) {
      delete env[key]
    }
  }
}
