import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { applyDisplay } from '../app/useConfigSync.js'
import { composerViewport } from '../lib/inputMetrics.js'

afterEach(resetUiState)

function mount() {
  let composer!: ReturnType<typeof useComposerState>

  function Harness() {
    composer = useComposerState({
      gw: { request: vi.fn(async () => ({})) } as any,
      submitRef: { current: () => {} },
      sys: vi.fn()
    })

    return <Text>{composer.state.input.length}</Text>
  }

  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 20 }) as any
  })

  return {
    close: () => instance.unmount(),
    paste: (text: string, bracketed = true, value = '') =>
      composer.actions.handleTextPaste({ bracketed, cursor: value.length, text, value })
  }
}

const lines = (count: number) => Array.from({ length: count }, (_, i) => `line ${i}`).join('\n')

it.each([
  ['49 lines', lines(49), true],
  ['9,900 characters', 'x'.repeat(9_900), true],
  ['60 lines', lines(60), false],
  ['10,100 characters', 'x'.repeat(10_100), false],
  // As text these would run something on Enter.
  ['26 lines of JSX with {!…}', `${lines(25)}\n{!loading && ready}`, false],
  ['a transcript that starts with /new', `/new\n${lines(25)}`, false],
  ['a notebook cell that starts with !', `!pip install x\n${lines(12)}`, false]
])('a paste of %s with no saved limits: stays text = %s', async (_name, text, staysText) => {
  applyDisplay({ config: { display: {} } }, vi.fn())
  const h = mount()

  try {
    expect((await h.paste(text))?.value === text).toBe(staysText)
  } finally {
    h.close()
  }
})

it('a paste piece from a terminal without bracketed paste keeps the line break it ends on', async () => {
  const h = mount()

  try {
    expect((await h.paste('one\ntwo\n', false))?.value).toBe('one\ntwo\n')
    expect((await h.paste('one\ntwo\n'))?.value).toBe('one\ntwo')
  } finally {
    h.close()
  }
})

it('a paste piece that ends inside `{!…}` does not stay text, or the joined expression would run', async () => {
  const h = mount()

  try {
    expect((await h.paste(`${lines(6)}\n{!load`, false))?.value).not.toContain('{!load')
  } finally {
    h.close()
  }
})

it('a long draft shows half a page that follows the cursor', () => {
  const draft = lines(49)

  expect(composerViewport(draft, null, 80, 24)).toEqual({ height: 49, rows: 12, scroll: 37 })
  expect(composerViewport(draft, { cursor: 0 }, 80, 24)).toEqual({ height: 49, rows: 12, scroll: 0 })
  expect(composerViewport('short', null, 80, 24)).toEqual({ height: 1, rows: 1, scroll: 0 })
})
