import assert from 'node:assert/strict'

import { test } from 'vitest'

import { stripTerminalIdentity } from './terminal-identity-env'

test('the embedded shell keeps the user env but not the launching terminal it is not running in', () => {
  const kept = {
    GIT_ASKPASS: '/x/askpass.sh',
    PATH: '/usr/bin',
    VSCODE_GIT_IPC_HANDLE: '/x/git.sock',
    ZELLIJ_CONFIG_DIR: '/x'
  }

  const env: NodeJS.ProcessEnv = {
    ...kept,
    KITTY_WINDOW_ID: '1',
    TERM_PROGRAM: 'ghostty',
    TMUX: '/tmp/tmux-1000/default,1,0', // no-tmp: ok — a fake $TMUX value, never opened
    TMUX_PANE: '%3',
    WT_SESSION: 'abc',
    ZED_TERM: 'true'
  }

  stripTerminalIdentity(env)

  assert.deepEqual(env, kept)
})
