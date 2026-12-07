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

const twoImages = [{ path: '/a.png' }, { path: '/b.png' }]

/** `/images` works from the images the submitted draft carried; no backend lookup needed. */
function runImages(arg: string, images: Array<{ path: string; sid?: string }> = []) {
  const sys = vi.fn()
  const request = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ detached: true }))
  const ctx: any = { gateway: { gw: { request } }, images, sid: 'sess', transcript: { sys } }

  imagesCommands[0]!.run(arg, ctx, `/images ${arg}`.trim())

  return { request, sys }
}

it('/images lists what the draft was carrying, one per line with its number', async () => {
  const { request, sys } = runImages('', twoImages)

  expect(request).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('attached images (2):')
  expect(sys).toHaveBeenCalledWith('1. /a.png')
  expect(sys).toHaveBeenCalledWith('2. /b.png')
})

it('/images says so when nothing is attached', async () => {
  const { sys } = runImages('list')

  expect(sys).toHaveBeenCalledWith('no images attached')
})

it('/images remove detaches the image at that number', async () => {
  const { request, sys } = runImages('remove 2', twoImages)
  await settle()

  expect(request).toHaveBeenCalledWith('image.detach', { path: '/b.png', session_id: 'sess' })
  expect(sys).toHaveBeenCalledWith('removed image #2')
})

it('/images remove targets the session the image was staged in, not the current one', async () => {
  const { request, sys } = runImages('remove 1', [{ path: '/a.png', sid: 'older-session' }])
  await settle()

  expect(request).toHaveBeenCalledWith('image.detach', { path: '/a.png', session_id: 'older-session' })
  expect(sys).toHaveBeenCalledWith('removed image #1')
})

it('/images remove says so when the gateway did not drop it', async () => {
  const sys = vi.fn()
  const request = vi.fn(async () => ({ detached: false }))
  const ctx: any = {
    gateway: { gw: { request } },
    images: [{ path: '/a.png' }],
    sid: 'sess',
    transcript: { sys }
  }

  imagesCommands[0]!.run('remove 1', ctx, '/images remove 1')
  await settle()

  expect(sys).toHaveBeenCalledWith('could not drop image #1 — it may still be sent')
})

it('/images remove rejects a number that is not attached', async () => {
  const { request, sys } = runImages('remove 5', twoImages)

  expect(request).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('no attached image #5')
})

it('/images clear detaches every image and reports how many', async () => {
  const { request, sys } = runImages('clear', twoImages)
  await settle()

  expect(request.mock.calls.map(([, params]) => (params as any).path)).toEqual(['/a.png', '/b.png'])
  expect(sys).toHaveBeenCalledWith('cleared 2 images')
})

it('/images clear says so when there was nothing to clear', async () => {
  const { request, sys } = runImages('clear')

  expect(request).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('no images attached')
})

it('/images with an unknown action prints the usage line', async () => {
  const { request, sys } = runImages('explode', twoImages)

  expect(request).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('usage: /images [list | remove <n> | clear]')
})
