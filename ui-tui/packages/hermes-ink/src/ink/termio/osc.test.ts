import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { supportsOsc52Clipboard } from '../../utils/env.js'

import {
  _resetLinuxCopyCache,
  link,
  setClipboard,
  shouldEmitClipboardSequence,
  shouldUseNativeClipboard
} from './osc.js'

describe('shouldEmitClipboardSequence', () => {
  it('suppresses local multiplexer clipboard OSC by default', () => {
    expect(shouldEmitClipboardSequence({ TMUX: '/tmp/tmux-1/default,1,0' } as NodeJS.ProcessEnv)).toBe(false)
    expect(shouldEmitClipboardSequence({ STY: '1234.pts-0.host' } as NodeJS.ProcessEnv)).toBe(false)
  })

  it('keeps OSC enabled for remote or plain local terminals', () => {
    expect(
      shouldEmitClipboardSequence({ SSH_CONNECTION: '1', TMUX: '/tmp/tmux-1/default,1,0' } as NodeJS.ProcessEnv)
    ).toBe(true)
    expect(shouldEmitClipboardSequence({ TERM: 'xterm-256color' } as NodeJS.ProcessEnv)).toBe(true)
  })

  it('honors explicit env override', () => {
    expect(
      shouldEmitClipboardSequence({
        HERMES_TUI_CLIPBOARD_OSC52: '1',
        TMUX: '/tmp/tmux-1/default,1,0'
      } as NodeJS.ProcessEnv)
    ).toBe(true)
    expect(
      shouldEmitClipboardSequence({ HERMES_TUI_COPY_OSC52: '0', TERM: 'xterm-256color' } as NodeJS.ProcessEnv)
    ).toBe(false)
  })

  it('HERMES_TUI_FORCE_OSC52 takes precedence over TMUX suppression', () => {
    // Without the override, local-in-tmux suppresses the OSC 52 sequence
    // so the terminal multiplexer path wins. FORCE_OSC52=1 flips that
    // back on for users whose tmux config supports passthrough.
    expect(shouldEmitClipboardSequence({ TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv)).toBe(false)
    expect(
      shouldEmitClipboardSequence({
        HERMES_TUI_FORCE_OSC52: '1',
        TMUX: '/tmp/t,1,0'
      } as NodeJS.ProcessEnv)
    ).toBe(true)
  })

  it('HERMES_TUI_FORCE_OSC52=0 suppresses OSC 52 even for remote or plain terminals', () => {
    expect(
      shouldEmitClipboardSequence({
        HERMES_TUI_FORCE_OSC52: '0',
        SSH_CONNECTION: '1'
      } as NodeJS.ProcessEnv)
    ).toBe(false)
  })
})

describe('supportsOsc52Clipboard', () => {
  it('returns false when terminal is null (detection failed)', () => {
    expect(supportsOsc52Clipboard(null)).toBe(false)
  })
})

// shouldUseNativeClipboard() encodes the gating logic that setClipboard()
// uses to decide whether to fire copyNative(). Testing it directly (rather
// than mocking copyNative inside setClipboard) matches the package's
// existing style — tests pass env/terminal as arguments instead of using
// vi.mock — and gives broader coverage of the env x terminal matrix.
describe('shouldUseNativeClipboard', () => {
  it('returns false over SSH (native would write to remote clipboard)', () => {
    // Over SSH the user's terminal is on the local end of the pty;
    // pbcopy/wl-copy/xclip on the remote machine would write to the wrong
    // clipboard. OSC 52 is the right path. Existing behaviour, preserved.
    expect(shouldUseNativeClipboard({ SSH_CONNECTION: '1' } as NodeJS.ProcessEnv, 'xterm')).toBe(false)
    expect(shouldUseNativeClipboard({ SSH_CONNECTION: '1' } as NodeJS.ProcessEnv, 'ghostty')).toBe(false)
    expect(shouldUseNativeClipboard({ SSH_CONNECTION: '1' } as NodeJS.ProcessEnv, null)).toBe(false)
  })

  it('returns true on plain local terminals (existing behaviour)', () => {
    // Non-allowlisted terminals — xterm, GNOME Terminal, Apple_Terminal,
    // alacritty (detection unreliable), iTerm2 (OSC 52 off by default).
    // These keep the native safety net firing. This is the bulk of the
    // existing user base; behaviour must not regress.
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'xterm')).toBe(true)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'iTerm.app')).toBe(true)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'Apple_Terminal')).toBe(true)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'alacritty')).toBe(true)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, null)).toBe(true)
  })

  it('returns false on allowlisted local terminals (the race-fix case)', () => {
    // Ghostty / kitty / WezTerm / Windows Terminal / VS Code — OSC 52
    // alone is reliable, native fallback racing it can corrupt the
    // clipboard (the wl-copy on Wayland symptom this PR fixes).
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'ghostty')).toBe(false)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'kitty')).toBe(false)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'WezTerm')).toBe(false)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'windows-terminal')).toBe(false)
    expect(shouldUseNativeClipboard({} as NodeJS.ProcessEnv, 'vscode')).toBe(false)
  })

  it('returns true inside tmux even on allowlisted outer terminal', () => {
    // detectTerminal() prefers TERM_PROGRAM over TMUX, so a tmux session
    // inside Ghostty reports terminal='ghostty'. But setClipboard() goes
    // through tmux load-buffer there, not raw OSC 52 — the wl-copy race
    // doesn't apply. Native is still useful since tmux's outer-terminal
    // forwarding depends on `set -g set-clipboard` + `allow-passthrough`.
    expect(shouldUseNativeClipboard({ TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv, 'ghostty')).toBe(true)
    expect(shouldUseNativeClipboard({ TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv, 'kitty')).toBe(true)
    expect(shouldUseNativeClipboard({ TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv, 'WezTerm')).toBe(true)
    expect(shouldUseNativeClipboard({ TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv, 'vscode')).toBe(true)
  })

  it('returns true inside GNU screen even on allowlisted outer terminal', () => {
    // Same reasoning as TMUX — STY indicates we're inside screen, which
    // has its own escape-sequence handling and we don't emit raw OSC 52.
    expect(shouldUseNativeClipboard({ STY: '1234.pts-0.host' } as NodeJS.ProcessEnv, 'ghostty')).toBe(true)
    expect(shouldUseNativeClipboard({ STY: '1234.pts-0.host' } as NodeJS.ProcessEnv, 'kitty')).toBe(true)
  })

  it('returns true when OSC 52 emission is disabled via HERMES_TUI_FORCE_OSC52=0', () => {
    // If we suppress OSC 52 (user override) AND skip native, the clipboard
    // write becomes a no-op. So when OSC 52 is off, native is the only
    // remaining path — keep it on regardless of terminal allowlist.
    expect(shouldUseNativeClipboard({ HERMES_TUI_FORCE_OSC52: '0' } as NodeJS.ProcessEnv, 'ghostty')).toBe(true)
    expect(shouldUseNativeClipboard({ HERMES_TUI_FORCE_OSC52: '0' } as NodeJS.ProcessEnv, 'kitty')).toBe(true)
    expect(shouldUseNativeClipboard({ HERMES_TUI_CLIPBOARD_OSC52: '0' } as NodeJS.ProcessEnv, 'WezTerm')).toBe(true)
    expect(shouldUseNativeClipboard({ HERMES_TUI_COPY_OSC52: 'no' } as NodeJS.ProcessEnv, 'vscode')).toBe(true)
  })

  it('returns true under TMUX even with HERMES_TUI_FORCE_OSC52=1 on an allowlisted terminal (tmux load-buffer path)', () => {
    // FORCE_OSC52=1 is the user explicitly opting INTO OSC 52 (e.g. they
    // have tmux set up for passthrough). On an allowlisted terminal the
    // race-avoidance still applies.
    expect(
      shouldUseNativeClipboard({ HERMES_TUI_FORCE_OSC52: '1', TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv, 'ghostty')
      // TMUX guard wins — native still fires because we're going through
      // tmux load-buffer, not raw OSC 52 to the terminal.
    ).toBe(true)
  })

  it('SSH_CONNECTION takes precedence over TMUX', () => {
    // Combined: SSH'd in and inside tmux on the remote. SSH_CONNECTION
    // gate fires first, native stays off (we use OSC 52 to reach the
    // local terminal).
    expect(shouldUseNativeClipboard({ SSH_CONNECTION: '1', TMUX: '/tmp/t,1,0' } as NodeJS.ProcessEnv, 'xterm')).toBe(
      false
    )
  })
})

describe('link', () => {
  it('strips C0, DEL and C1 controls from the URL so it cannot terminate OSC 8 early', () => {
    const ESC = String.fromCharCode(27)
    const BEL = String.fromCharCode(7)
    const out = link(`https://example.com/x${BEL}${ESC}]2;T${BEL}\u009b2J\u007f`)

    expect(out).not.toContain(`${ESC}]2;`)
    expect(out).not.toContain('\u009b')
    expect(out).toContain(';https://example.com/x]2;T2J')
  })
})

// A real spawned stand-in for wl-copy on PATH that records how it was called. Without --type the
// real one offers a copied PEM certificate only as application/x-pem-file.
describe.skipIf(process.platform !== 'linux')('setClipboard on Wayland', () => {
  let dir: string

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'hermes-wl-copy-'))
    writeFileSync(join(dir, 'wl-copy'), `#!/bin/sh\necho "$*" >> "${dir}/calls"\n/bin/cat > /dev/null\n`)
    chmodSync(join(dir, 'wl-copy'), 0o755)
    vi.stubEnv('PATH', dir)
    vi.stubEnv('WAYLAND_DISPLAY', 'wayland-9')
    vi.stubEnv('HERMES_TUI_FORCE_OSC52', '0')
    vi.stubEnv('SSH_CONNECTION', undefined)
    vi.stubEnv('TMUX', undefined)
    _resetLinuxCopyCache()
  })

  afterEach(() => {
    vi.unstubAllEnvs()
    _resetLinuxCopyCache()
    rmSync(dir, { force: true, recursive: true })
  })

  it('offers every copy as plain text, the probe included', async () => {
    const calls = () =>
      existsSync(join(dir, 'calls')) ? readFileSync(join(dir, 'calls'), 'utf8').trim().split('\n') : []

    await setClipboard('-----BEGIN CERTIFICATE-----')
    await vi.waitFor(() => expect(calls()).toHaveLength(2), { timeout: 4000 })
    expect(calls()).toEqual(['--type text/plain', '--type text/plain'])
  })
})
