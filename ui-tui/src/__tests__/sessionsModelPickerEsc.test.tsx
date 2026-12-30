import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { getInputSelection } from '../app/inputSelectionStore.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useInputHandlers } from '../app/useInputHandlers.js'
import { ActiveSessionSwitcher } from '../components/activeSessionSwitcher.js'
import { DEFAULT_THEME } from '../theme.js'

const WAIT = { interval: 10, timeout: 5_000 }
let unmount = () => {}

afterEach(() => {
  unmount()
  resetUiState()
  resetOverlayState()
})

it(
  'Esc in the model picker inside Sessions goes back to the new-session draft, then closes Sessions',
  async () => {
    patchUiState({ busy: false, sid: 'owner' })
    patchOverlayState({ sessions: true })
    const stdin = Object.assign(new PassThrough(), { isTTY: true, ref: vi.fn(), setRawMode: vi.fn(), unref: vi.fn() })
    const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 40 })
    let output = ''
    stdout.on('data', chunk => (output += chunk.toString()))
    const provider = {
      authenticated: true,
      is_current: true,
      models: ['qwen/qwen3-max'],
      name: 'Nous Portal',
      slug: 'nous',
      total_models: 1
    }
    const gw = {
      isCanonical: true,
      off: vi.fn(),
      on: vi.fn(),
      request: vi.fn(async (method: string) =>
        method === 'model.options' ? { model: 'qwen/qwen3-max', providers: [provider] } : { sessions: [] }
      )
    }
    const close = vi.fn(() => patchOverlayState({ sessions: false }))

    function Harness() {
      useInputHandlers({
        actions: { countPrompts: () => 0, openBacktrack: vi.fn(), sys: vi.fn() },
        composer: {
          actions: { clearIn: vi.fn() },
          refs: {},
          state: { completions: [], input: '', inputBuf: [], queueEditIdx: null, tokens: [] }
        },
        gateway: { gw },
        terminal: { hasSelection: false, stdout },
        voice: { recordKey: 'ctrl+b' },
        wheelStep: 3
      } as any)

      return (
        <ActiveSessionSwitcher
          {...({
            currentSessionId: null,
            gw,
            onCancel: close,
            onClose: vi.fn(),
            onNew: vi.fn(),
            onNewPrompt: vi.fn(),
            onResume: vi.fn(),
            onSelect: vi.fn(),
            t: DEFAULT_THEME
          } as any)}
        />
      )
    }

    const instance = renderSync(<Harness />, {
      exitOnCtrlC: false,
      patchConsole: false,
      stdin: stdin as any,
      stdout: stdout as any
    })
    unmount = () => instance.unmount()

    const press = async (keys: string, landed: () => void) => {
      output = ''
      stdin.write(keys)
      await vi.waitFor(landed, WAIT)
    }

    // The prompt starts taking keys in an effect that runs after its first frame is painted, so wait for
    // that effect, not the frame: text typed in between is dropped.
    await vi.waitFor(() => expect(getInputSelection()).not.toBeNull(), WAIT)
    await press('fix the login', () => expect(output).toContain('fix the login'))
    await press('\t', () => expect(output).toContain('Nous Portal'))

    await press('\x1b', () => expect(output).toContain('fix the login'))
    expect(getOverlayState().sessions).toBe(true)

    await press('\x1b', () => expect(getOverlayState().sessions).toBe(false))
    expect(close).toHaveBeenCalledTimes(1)
  },
  6 * WAIT.timeout
)
