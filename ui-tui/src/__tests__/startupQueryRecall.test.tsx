import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { useSubmission } from '../app/useSubmission.js'

const launch = vi.hoisted(() => ({ query: '' }))
const history = vi.hoisted(() => ({ items: ['an older prompt'], saved: [] as string[] }))

vi.mock('../config/env.js', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  get STARTUP_QUERY() {
    return launch.query
  }
}))
vi.mock('@hermes/shared/prompt-history', () => ({
  append: (line: string) => {
    if (history.items.at(-1) !== line.trim()) {
      history.items.push(line.trim())
    }

    history.saved.push(line.trim())
  },
  load: () => history.items
}))

afterEach(resetUiState)

// [launch prompt, saved for later sessions]
it.each([
  ['Reply with only the word: hi', true],
  ['!important: say hi', false],
  ['/clear is which command?', false]
])('recalls the launch prompt %j, and sending it again never runs it', async (query, saved) => {
  launch.query = query
  history.items = ['an older prompt']
  history.saved = []
  patchUiState({ sid: 'owner' })
  const request = vi.fn(async (_method: string, _params?: { text?: string }) => ({ status: 'started' }))
  const gw = { isCanonical: true, request } as any
  const slashRef = { current: vi.fn(() => true) }
  const submitRef = { current: (_value: string) => {} }
  let composer!: ReturnType<typeof useComposerState>
  let submission!: ReturnType<typeof useSubmission>

  function Harness() {
    composer = useComposerState({ gw, submitRef, sys: vi.fn() })
    submission = useSubmission({
      appendMessage: vi.fn(),
      composerActions: composer.actions,
      composerRefs: composer.refs,
      composerState: composer.state,
      gw,
      setLastUserMsg: vi.fn(),
      slashRef,
      submitRef,
      sys: vi.fn()
    })

    return <Text>{composer.state.input}</Text>
  }

  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 20 }) as any
  })

  const sent = () =>
    request.mock.calls.flatMap(([method, params]) => (method === 'prompt.submit' ? [params?.text?.trim()] : []))

  try {
    submission.submitLiteral(query)
    await vi.waitFor(() => expect(sent()).toEqual([query]))

    const recalled = composer.refs.historyRef.current.at(-1)!
    expect(recalled.trim()).toBe(query)
    patchUiState({ busy: false })
    void submission.submit(recalled)
    await vi.waitFor(() => expect(sent()).toEqual([query, query]))
    expect(composer.refs.historyRef.current.at(-1)).toBe(recalled)
    expect(history.saved.includes(query)).toBe(saved)
    expect(slashRef.current).not.toHaveBeenCalled()
    expect(request.mock.calls.map(([method]) => method)).not.toContain('shell.exec')
  } finally {
    instance.unmount()
    instance.cleanup()
  }
})
