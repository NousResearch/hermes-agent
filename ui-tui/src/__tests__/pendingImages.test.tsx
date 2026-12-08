import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { imagesCommands } from '../app/slash/commands/images.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { TextInput } from '../components/textInput.js'

class FakeInput extends EventEmitter {
  chunks: string[] = []
  isRaw = false
  isTTY = true
  readableLength = 0
  ref = vi.fn()
  setEncoding = vi.fn()
  unref = vi.fn()

  read() {
    const next = this.chunks.shift() ?? null

    this.readableLength = this.chunks.length

    return next
  }

  send(chunk: string) {
    this.chunks.push(chunk)
    this.readableLength = this.chunks.length
    this.emit('readable')
  }

  setRawMode = vi.fn((enabled: boolean) => {
    this.isRaw = enabled
  })
}

const settle = async () => {
  for (let i = 0; i < 4; i++) {
    await new Promise(resolve => setTimeout(resolve, 20))
  }
}

const unmounts: Array<() => void> = []

afterEach(() => {
  unmounts.splice(0).forEach(fn => fn())
  resetUiState()
})

/** The real composer hook behind the real TextInput; `image.attach` answers at once. */
function mount() {
  resetUiState()
  patchUiState({ sid: 'sess' })

  const request = vi.fn((method: string, params: { path?: string }) => {
    if (method === 'image.attach') {
      return Promise.resolve({ attached: true, name: params.path, path: params.path })
    }

    return Promise.resolve({})
  })

  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 24 })
  let composer!: ReturnType<typeof useComposerState>

  function Harness() {
    composer = useComposerState({ gw: { request } as any, submitRef: { current: () => {} }, sys: vi.fn() })

    return (
      <TextInput
        columns={100}
        onChange={value => {
          composer.actions.syncTokens(value)
          composer.actions.setInput(value)
        }}
        onPaste={composer.actions.handleTextPaste}
        value={composer.state.input}
      />
    )
  }

  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmounts.push(() => {
    instance.unmount()
    instance.cleanup()
  })

  return {
    request,
    stdin,
    get composer() {
      return composer
    },
    detachPaths: () =>
      request.mock.calls.filter(([method]) => method === 'image.detach').map(([, params]) => (params as any).path),
    attach: async (paths: string[]) => {
      for (const path of paths) {
        await composer.actions.attachImagePath(path)
      }
    }
  }
}

it('discarding a draft releases its images at the gateway', async () => {
  const h = mount()
  await settle()
  await h.attach(['/a.png'])
  await settle()

  expect(h.composer.state.input).toBe('[[ Image 1 ]]')

  h.composer.actions.discardDraft()
  await settle()

  expect(h.composer.state.input).toBe('')
  expect(h.composer.refs.tokensRef.current).toEqual([])
  expect(h.detachPaths()).toEqual(['/a.png'])
})

it('a submit-time clear does not detach: those images ride along with the turn', async () => {
  const h = mount()
  await settle()
  await h.attach(['/a.png'])
  await settle()

  h.composer.actions.clearIn()
  await settle()

  expect(h.composer.state.input).toBe('')
  expect(h.detachPaths()).toEqual([])
})

it('drops only the newest image and leaves the typed draft alone', async () => {
  const h = mount()
  await settle()
  await h.attach(['/a.png', '/b.png'])
  await settle()
  h.composer.actions.setInput(`${h.composer.state.input} look at these`)
  await settle()

  expect(h.composer.actions.dropLastImage()).toBe(true)
  await settle()

  expect(h.composer.state.input).toBe('[[ Image 1 ]] look at these')
  expect(h.composer.refs.tokensRef.current.map(token => token.path)).toEqual(['/a.png'])
  expect(h.detachPaths()).toEqual(['/b.png'])

  expect(h.composer.actions.dropLastImage()).toBe(true)
  await settle()

  expect(h.composer.state.input).toBe('look at these')
  expect(h.detachPaths()).toEqual(['/b.png', '/a.png'])

  expect(h.composer.actions.dropLastImage()).toBe(false)
})

it('detaches under the session the image was staged in, even after a switch', async () => {
  const h = mount()
  await settle()
  await h.attach(['/a.png'])
  await settle()

  patchUiState({ sid: 'other-session' })
  h.composer.actions.dropLastImage()
  await settle()

  expect(h.request).toHaveBeenCalledWith('image.detach', { path: '/a.png', session_id: 'sess' })
})

it('removing one pending image keeps the other chips and the typed text', async () => {
  const h = mount()
  await settle()
  await h.attach(['/a.png', '/b.png'])
  await settle()
  h.composer.actions.setInput(`${h.composer.state.input} look at these`)
  await settle()

  expect(h.composer.actions.pendingImages().map(token => token.path)).toEqual(['/a.png', '/b.png'])

  expect(h.composer.actions.removeImageAt(0)).toBe(true)
  await settle()

  expect(h.composer.state.input).toBe('[[ Image 2 ]] look at these')
  expect(h.composer.refs.tokensRef.current.map(token => token.path)).toEqual(['/b.png'])
  expect(h.detachPaths()).toEqual(['/a.png'])

  expect(h.composer.actions.removeImageAt(4)).toBe(false)
})

it('clearing the pending images keeps the text the user typed', async () => {
  const h = mount()
  await settle()
  await h.attach(['/a.png', '/b.png'])
  await settle()
  h.composer.actions.setInput(`${h.composer.state.input} look at these`)
  await settle()

  expect(h.composer.actions.clearImages()).toBe(2)
  await settle()

  expect(h.composer.state.input).toBe('look at these')
  expect(h.composer.refs.tokensRef.current).toEqual([])
  expect(h.detachPaths()).toEqual(['/a.png', '/b.png'])
  expect(h.composer.actions.clearImages()).toBe(0)
})

/**
 * `/images` reads and edits the LIVE draft through the composer — never its own copy of the
 * submitted token list. That is what lets a second `/images` still see images a first one left in
 * place; the earlier design cleared the composer and then could not name what it had stranded.
 */
function runImages(arg: string, paths: string[] = []) {
  const sys = vi.fn()
  let pending = paths.map((path, index) => ({ kind: 'image' as const, index: index + 1, label: '', path }))

  const removeImageAt = vi.fn((index: number) => {
    if (!pending[index]) {
      return false
    }

    pending = pending.filter((_, at) => at !== index)

    return true
  })

  const clearImages = vi.fn(() => {
    const gone = pending.length
    pending = []

    return gone
  })

  const ctx: any = {
    composer: { pendingImages: () => pending, removeImageAt, clearImages },
    sid: 'sess',
    transcript: { sys }
  }

  imagesCommands[0]!.run(arg, ctx, `/images ${arg}`.trim())

  return { sys, removeImageAt, clearImages, pending: () => pending }
}

it('/images lists the draft images, one per line with its number', async () => {
  const { sys, removeImageAt, clearImages } = runImages('', ['/a.png', '/b.png'])

  expect(removeImageAt).not.toHaveBeenCalled()
  expect(clearImages).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('attached images (2):')
  expect(sys).toHaveBeenCalledWith('1. /a.png')
  expect(sys).toHaveBeenCalledWith('2. /b.png')
})

it('/images says so when nothing is attached', async () => {
  const { sys } = runImages('list')

  expect(sys).toHaveBeenCalledWith('no images attached')
})

it('/images remove drops the image at that number and leaves the rest', async () => {
  const { sys, removeImageAt, pending } = runImages('remove 2', ['/a.png', '/b.png'])

  expect(removeImageAt).toHaveBeenCalledWith(1)
  expect(pending().map(image => image.path)).toEqual(['/a.png'])
  expect(sys).toHaveBeenCalledWith('removed image #2')
})

it('/images remove rejects a number that is not attached', async () => {
  const { sys, removeImageAt } = runImages('remove 5', ['/a.png', '/b.png'])

  expect(removeImageAt).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('no attached image #5')
})

it('/images remove without a number prints the usage line', async () => {
  const { sys, removeImageAt } = runImages('remove', ['/a.png'])

  expect(removeImageAt).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('usage: /images [list | remove <n> | clear]')
})

it('/images clear drops every image and reports how many', async () => {
  const { sys, clearImages, pending } = runImages('clear', ['/a.png', '/b.png'])

  expect(clearImages).toHaveBeenCalled()
  expect(pending()).toEqual([])
  expect(sys).toHaveBeenCalledWith('cleared 2 images')
})

it('/images clear says so when there was nothing to clear', async () => {
  const { sys, clearImages } = runImages('clear')

  expect(clearImages).toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('no images attached')
})

it('/images with an unknown action prints the usage line', async () => {
  const { sys, removeImageAt, clearImages } = runImages('explode', ['/a.png'])

  expect(removeImageAt).not.toHaveBeenCalled()
  expect(clearImages).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('usage: /images [list | remove <n> | clear]')
})

