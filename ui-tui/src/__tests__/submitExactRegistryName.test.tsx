import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { setSlashCatalog } from '../app/slashCatalog.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { useSubmission } from '../app/useSubmission.js'

const flush = () => new Promise<void>(resolve => setImmediate(resolve))

/** The real composer + submission hooks; `complete.slash` answers like the classic CLI's completer,
 *  which ranks the longer `/platforms` first for a fully typed `/platform`. */
function mount() {
  resetUiState()
  patchUiState({ sid: 'owner' })

  const request = vi.fn((method: string) =>
    Promise.resolve(
      method === 'complete.slash'
        ? { items: [{ display: '/platforms', kind: 'command', text: 'platforms' }], replace_from: 1 }
        : {}
    )
  )

  const gw = { isCanonical: true, request } as any
  const ran: string[] = []
  const submitRef = { current: (_value: string) => {} }
  const slashRef = { current: (value: string) => (ran.push(value), true) }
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

  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 20 })

  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: new PassThrough() as any,
    stdout: stdout as any
  })

  return {
    get composer() {
      return composer
    },
    close() {
      instance.unmount()
      instance.cleanup()
    },
    ran,
    async type(text: string) {
      composer.actions.setInput(text)
      await vi.waitFor(() => expect(composer.state.completions.length).toBeGreaterThan(0))
    },
    async submit(text: string) {
      submission.submit(text)
      await flush()
    }
  }
}

afterEach(() => {
  setSlashCatalog(null)
  resetUiState()
})

it('runs a fully typed registry command as typed instead of accepting the completion', async () => {
  setSlashCatalog({
    canon: { '/platforms': '/platforms' },
    categories: [],
    commands: { '/pause': { slash_exec: false }, '/platforms': {} },
    pairs: [],
    skillCount: 0,
    sub: {}
  })

  const h = mount()

  try {
    await h.type('/pause')
    await h.submit('/pause')

    expect(h.ran).toEqual(['/pause'])
  } finally {
    h.close()
  }
})

// The backend's catalog lists a retired name only under `retired`, never in `commands`.
it('runs a retired name as typed so its rename notice answers, instead of the completion', async () => {
  setSlashCatalog({
    canon: { '/platforms': '/platforms' },
    categories: [],
    commands: { '/platforms': {} },
    pairs: [],
    retired: { '/platform': '`/platform` is now `/platforms`.' },
    skillCount: 0,
    sub: {}
  })

  const h = mount()

  try {
    await h.type('/platform')
    await h.submit('/platform')

    expect(h.composer.state.input).not.toBe('/platforms')
    expect(h.ran).toEqual(['/platform'])
  } finally {
    h.close()
  }
})

it('still accepts the completion for a partial name', async () => {
  setSlashCatalog({ canon: {}, categories: [], commands: { '/platforms': {} }, pairs: [], skillCount: 0, sub: {} })

  const h = mount()

  try {
    await h.type('/platf')
    await h.submit('/platf')

    // Accepting the completion is a setInput whose commit React's scheduler may defer past one
    // macrotask when its 5ms slice runs out, so wait for the commit instead of a fixed flush.
    await vi.waitFor(() => expect(h.composer.state.input).toBe('/platforms'))
    expect(h.ran).toEqual([])
  } finally {
    h.close()
  }
})
