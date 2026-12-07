import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useInputHandlers } from '../app/useInputHandlers.js'

class FakeInput extends EventEmitter {
  chunks: string[] = []
  isRaw = false
  isTTY = true
  readableLength = 0
  ref = vi.fn()
  unref = vi.fn()
  setEncoding = vi.fn()
  setRawMode = vi.fn()

  read() {
    const next = this.chunks.shift() ?? null

    this.readableLength = this.chunks.length

    return next
  }

  send(data: string) {
    this.chunks.push(data)
    this.readableLength = this.chunks.length
    this.emit('readable')
  }
}

const wait = () => new Promise(resolve => setTimeout(resolve, 70))
let unmount = () => {}

beforeEach(() => {
  resetUiState()
  resetOverlayState()
  patchUiState({ busy: false, sid: 'owner' })
})

afterEach(() => {
  unmount()
  resetUiState()
  resetOverlayState()
})

/** The real key handler over a draft that already holds typed text and one image chip. */
function mount(dropLastImage: () => boolean) {
  const clearIn = vi.fn()
  const discardDraft = vi.fn()
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

  function Harness() {
    useInputHandlers({
      actions: { countPrompts: () => 1, openBacktrack: vi.fn(), sys: vi.fn() },
      composer: {
        actions: { clearIn, discardDraft, dropLastImage },
        refs: {},
        state: {
          completions: [],
          input: 'hello [[ Image 1 ]]',
          inputBuf: [],
          queueEditIdx: null,
          tokens: []
        }
      },
      gateway: { gw: { isCanonical: true } },
      terminal: { hasSelection: false, stdout },
      voice: { recordKey: 'ctrl+b' },
      wheelStep: 3
    } as any)

    return null
  }

  const instance = renderSync(<Harness />, {
    exitOnCtrlC: false,
    patchConsole: false,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmount = () => instance.unmount()

  return { clearIn, discardDraft, stdin }
}

it('Ctrl+C drops the newest image before it touches the typed draft', async () => {
  const dropLastImage = vi.fn(() => true)
  const { clearIn, discardDraft, stdin } = mount(dropLastImage)

  await wait()
  stdin.send('\x03')
  await wait()
  await wait()

  expect(dropLastImage).toHaveBeenCalledTimes(1)
  expect(discardDraft).not.toHaveBeenCalled()
  expect(clearIn).not.toHaveBeenCalled()
})

it('Ctrl+C clears the draft once no image is left to drop', async () => {
  const dropLastImage = vi.fn(() => false)
  const { discardDraft, stdin } = mount(dropLastImage)

  await wait()
  stdin.send('\x03')
  await wait()
  await wait()

  expect(dropLastImage).toHaveBeenCalledTimes(1)
  expect(discardDraft).toHaveBeenCalledTimes(1)
})
