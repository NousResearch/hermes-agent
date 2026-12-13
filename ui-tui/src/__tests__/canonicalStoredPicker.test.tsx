import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { expect, it, vi } from 'vitest'

import { ActiveSessionSwitcher } from '../components/activeSessionSwitcher.js'
import { DEFAULT_THEME } from '../theme.js'

// vi.waitFor's 1 s default is shorter than a first Ink frame on a loaded CI host.
const WAIT = { timeout: 10_000 }
const ALT_C = '\u001Bc'
const liveRow = {
  id: 'live',
  session_id: 'live',
  title: 'Current conversation',
  started_at: 2,
  message_count: 1,
  running: false
}
const oldRow = {
  id: 'old',
  session_id: 'old',
  title: 'Retained old conversation',
  source: 'cli',
  started_at: 1,
  message_count: 2
}
const cronRow = {
  id: 'nightly',
  session_id: 'nightly',
  title: 'Nightly report',
  source: 'cron',
  started_at: 3,
  message_count: 4
}

type StoredParams = { include_cron?: boolean; scope?: string; cursor?: string }

/** A canonical switcher whose stored history is answered by *stored*; the live feed is one session. */
function mountSwitcher(stored: (params: StoredParams) => Promise<unknown>) {
  const request = vi.fn(async (_method: string, params: StoredParams) =>
    params.scope === 'stored' ? stored(params) : { scope: 'live', sessions: [liveRow] }
  )
  const stdin = Object.assign(new PassThrough(), { isTTY: true, setRawMode: vi.fn(), ref: vi.fn(), unref: vi.fn() })
  const stdout = Object.assign(new PassThrough(), { columns: 100, rows: 30, isTTY: false })
  const out = { text: '' }
  stdout.on('data', chunk => {
    out.text += chunk.toString()
  })
  const onNewPrompt = vi.fn()
  const onResume = vi.fn()
  const element = (
    <ActiveSessionSwitcher
      currentSessionId="live"
      gw={{ isCanonical: true, request } as any}
      onCancel={vi.fn()}
      onClose={vi.fn()}
      onNew={vi.fn()}
      onNewPrompt={onNewPrompt}
      onResume={onResume}
      onSelect={vi.fn()}
      t={DEFAULT_THEME}
    />
  )
  const instance = renderSync(element, {
    stdin: stdin as any,
    stdout: stdout as any,
    stderr: new PassThrough() as any,
    patchConsole: false
  })
  // The current frame, not the accumulated stream: what the user sees now.
  const frame = () => {
    out.text = ''
    instance.rerender(React.cloneElement(element))

    return out.text
  }
  const storedCalls = () =>
    request.mock.calls.filter(([, params]) => params.scope === 'stored').map(([, params]) => params.include_cron)

  return { frame, instance, onNewPrompt, onResume, out, request, stdin, storedCalls }
}

it('pages past a cron-only batch on gateways that reject include_cron', async () => {
  const { frame, instance, stdin } = mountSwitcher(async params => {
    if ('include_cron' in params) {
      throw new Error('invalid_params')
    }
    return params.cursor ? { sessions: [oldRow] } : { sessions: [cronRow], next_cursor: 'older' }
  })
  try {
    await vi.waitFor(() => expect(frame()).toContain('Retained old conversation'), WAIT)
    expect(frame()).not.toContain('Nightly report')
    stdin.write(ALT_C)
    await vi.waitFor(() => expect(frame()).toContain('Nightly report'), WAIT)
  } finally {
    instance.unmount()
  }
})

it('hides cron runs until Alt+C, then lists them and keeps the selected conversation', async () => {
  const { frame, instance, onResume, out, request, stdin } = mountSwitcher(async params => ({
    scope: 'stored',
    sessions: params.include_cron ? [cronRow, oldRow] : [oldRow]
  }))

  try {
    await vi.waitFor(() => expect(frame()).toContain('Retained old conversation'), WAIT)
    expect(out.text).toContain('[ ] Include cron sessions')
    expect(out.text).toContain('Alt+C')
    expect(out.text).not.toContain('Nightly report')
    expect(request).toHaveBeenCalledWith('session.list', { limit: 200, scope: 'stored', include_cron: false })

    stdin.write('\u001B[B') // live row -> the stored conversation
    stdin.write(ALT_C)
    await vi.waitFor(() => {
      expect(request).toHaveBeenCalledWith('session.list', { limit: 200, scope: 'stored', include_cron: true })
      expect(frame()).toContain('Nightly report')
    }, WAIT)
    expect(out.text).toContain('[x] Include cron sessions')
    // The cron run was inserted above the selected row: the selection follows the conversation, not the index.
    await vi.waitFor(() => {
      frame()
      stdin.write('\r')
      expect(onResume).toHaveBeenCalled()
    }, WAIT)
    expect(onResume.mock.calls[0]).toEqual(['old'])
  } finally {
    instance.unmount()
  }
})

it('toggles from the new row without typing into its draft', async () => {
  const { frame, instance, onNewPrompt, stdin, storedCalls } = mountSwitcher(async () => ({
    scope: 'stored',
    sessions: [oldRow]
  }))
  const pause = () => new Promise(resolve => setTimeout(resolve, 50))

  try {
    await vi.waitFor(() => expect(frame()).toContain('Retained old conversation'), WAIT)
    stdin.write('\u001B[A') // live row -> the new row, whose prompt now takes typed keys
    await vi.waitFor(() => expect(frame()).toContain('prompt ›'), WAIT)

    for (const keys of ['z', 'q', ALT_C]) {
      stdin.write(keys)
      await pause()
    }

    await vi.waitFor(() => expect(storedCalls()).toEqual([false, true]), WAIT)
    await vi.waitFor(() => {
      frame()
      stdin.write('\r')
      expect(onNewPrompt).toHaveBeenCalled()
    }, WAIT)
    expect(onNewPrompt.mock.calls[0]).toEqual(['zq', undefined])
  } finally {
    instance.unmount()
  }
})

it('shows only the newest history answer when toggles outrun their responses', async () => {
  const pending: Array<{ reject: (error: Error) => void; resolve: (value: unknown) => void }> = []
  const { frame, instance, out, stdin, storedCalls } = mountSwitcher(
    () => new Promise((resolve, reject) => pending.push({ reject, resolve }))
  )
  const settle = () => new Promise(resolve => setTimeout(resolve, 50))

  try {
    await vi.waitFor(() => expect(pending).toHaveLength(1), WAIT)
    pending[0]!.resolve({ scope: 'stored', sessions: [oldRow] })
    await vi.waitFor(() => expect(frame()).toContain('Retained old conversation'), WAIT)

    stdin.write(ALT_C)
    await vi.waitFor(() => expect(pending).toHaveLength(2), WAIT)
    stdin.write(ALT_C)
    await vi.waitFor(() => expect(pending).toHaveLength(3), WAIT)
    expect(storedCalls()).toEqual([false, true, false])

    // The newest request (cron hidden) answers first; the superseded one (cron shown) answers after it.
    pending[2]!.resolve({ scope: 'stored', sessions: [oldRow] })
    await settle()
    pending[1]!.resolve({ scope: 'stored', sessions: [cronRow, oldRow] })
    await settle()
    await vi.waitFor(() => expect(frame()).toContain('[ ] Include cron sessions'), WAIT)
    expect(out.text).not.toContain('Nightly report')

    // A superseded failure is not reported either, and does not replace the list on screen.
    stdin.write(ALT_C)
    await vi.waitFor(() => expect(pending).toHaveLength(4), WAIT)
    stdin.write(ALT_C)
    await vi.waitFor(() => expect(pending).toHaveLength(5), WAIT)
    pending[4]!.resolve({ scope: 'stored', sessions: [oldRow] })
    await settle()
    pending[3]!.reject(new Error('gateway went away'))
    await settle()
    await vi.waitFor(() => expect(frame()).toContain('Retained old conversation'), WAIT)
    expect(out.text).not.toContain('error:')
  } finally {
    instance.unmount()
  }
})

it('renders and resumes stored history alongside live canonical sessions', async () => {
  const request = vi.fn(async (_method: string, params: { scope?: string }) => ({
    scope: params.scope ?? 'live',
    sessions:
      params.scope === 'stored'
        ? [
            {
              id: 'old',
              session_id: 'old',
              title: 'Retained old conversation',
              source: 'cli',
              started_at: 1,
              message_count: 2
            }
          ]
        : [
            {
              id: 'live',
              session_id: 'live',
              title: 'Current conversation',
              started_at: 2,
              message_count: 1,
              running: false
            }
          ]
  }))
  const stdin = Object.assign(new PassThrough(), { isTTY: true, setRawMode: vi.fn(), ref: vi.fn(), unref: vi.fn() })
  const stdout = Object.assign(new PassThrough(), { columns: 100, rows: 30, isTTY: false })
  let output = ''
  stdout.on('data', chunk => {
    output += chunk.toString()
  })
  const onResume = vi.fn()
  const element = (
    <ActiveSessionSwitcher
      currentSessionId="live"
      gw={{ isCanonical: true, request } as any}
      onCancel={vi.fn()}
      onClose={vi.fn()}
      onNew={vi.fn()}
      onNewPrompt={vi.fn()}
      onResume={onResume}
      onSelect={vi.fn()}
      t={DEFAULT_THEME}
    />
  )
  const instance = renderSync(element, {
    stdin: stdin as any,
    stdout: stdout as any,
    stderr: new PassThrough() as any,
    patchConsole: false
  })
  try {
    await vi.waitFor(() =>
      expect(request).toHaveBeenCalledWith('session.list', { limit: 200, scope: 'stored', include_cron: false })
    )
    instance.rerender(element)
    await vi.waitFor(() => expect(output).toContain('Retained old conversation'))
    expect(output).toContain('Current conversation')
    stdin.write('\u001B[B')
    await vi.waitFor(() => {
      instance.rerender(React.cloneElement(element))
      stdin.write('\r')
      expect(onResume).toHaveBeenCalledWith('old')
    })
  } finally {
    instance.unmount()
  }
})
