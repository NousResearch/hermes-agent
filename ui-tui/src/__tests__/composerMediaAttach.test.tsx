import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { TextInput } from '../components/textInput.js'
import { mediaKindOfDrop } from '../lib/mediaAttachments.js'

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

// The real composer hook behind the real TextInput; the gateway answers media.attach for clips
// and image.attach for anything else, at once (or rejects both with `fail`).
function mount(fail?: Error) {
  resetUiState()
  patchUiState({ sid: 'sess' })

  const request = vi.fn((method: string, params: { path?: string }) => {
    const path = params.path ?? ''

    if (fail && (method === 'media.attach' || method === 'image.attach')) {
      return Promise.reject(fail)
    }

    if (method === 'media.attach') {
      const [file, ...rest] = path.split(' ')
      const kind = /\.(?:mp4|mov|webm)$/.test(file!) ? 'video' : 'audio'

      return Promise.resolve({
        attached: true,
        count: 1,
        kind,
        name: file!.split('/').pop(),
        path: file,
        remainder: rest.join(' ')
      })
    }

    if (method === 'image.attach') {
      return Promise.resolve({ attached: true, name: path, path })
    }

    return Promise.resolve({})
  })

  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 24 })
  let composer!: ReturnType<typeof useComposerState>
  const sys = vi.fn()

  function Harness() {
    composer = useComposerState({ gw: { request } as any, submitRef: { current: () => {} }, sys })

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
    sys,
    get composer() {
      return composer
    },
    paste: (text: string) => stdin.send(`\x1b[200~${text}\x1b[201~`)
  }
}

const methods = (h: ReturnType<typeof mount>) => h.request.mock.calls.map(([method]) => method)

it('routes audio and video by extension, and only those', () => {
  expect(mediaKindOfDrop('~/beeps.WAV')).toBe('audio')
  expect(mediaKindOfDrop("'/My Clips/clip.mp4' what happens here?")).toBe('video')
  expect(mediaKindOfDrop('~/shot.png about song.mp3')).toBeNull()
  expect(mediaKindOfDrop('/notes.txt')).toBeNull()
})

it('a pasted audio path calls media.attach and lands a chip with its caption; an image path still calls image.attach', async () => {
  const h = mount()
  await settle()
  h.paste('/tmp/beeps.wav what is this')
  await settle()

  expect(methods(h)).toEqual(['media.attach'])
  expect(h.composer.state.input).toBe('[[ Audio: beeps.wav ]] what is this')
  expect(h.composer.refs.tokensRef.current).toEqual([
    { kind: 'media', label: '[[ Audio: beeps.wav ]]', media: 'audio', path: '/tmp/beeps.wav' }
  ])

  h.paste('/tmp/shot.png')
  await settle()
  expect(methods(h)).toEqual(['media.attach', 'image.attach'])
})

it('/image with a video path attaches it through media.attach as a video chip', async () => {
  const h = mount()
  await settle()
  await h.composer.actions.attachImagePath('/v/clip.mp4')
  await settle()

  expect(methods(h)).toEqual(['media.attach'])
  expect(h.composer.state.input).toBe('[[ Video: clip.mp4 ]]')
})

it('an attach the gateway never answers says Hermes is slow, never the method or the timeout', async () => {
  for (const [path, method] of [
    ['/v/clip.mp4', 'media.attach'],
    ['/i/shot.png', 'image.attach']
  ] as const) {
    const h = mount(new Error(`request timed out after 120s: ${method}`))
    await settle()
    await h.composer.actions.attachImagePath(path)
    await settle()

    const shown = h.sys.mock.calls.map(([line]) => String(line)).join('\n')
    expect(shown).toMatch(/taking too long/)
    expect(shown).not.toMatch(/attach|120s|timed out/)
  }
})

it('deleting a clip chip detaches that clip from the standalone queue', async () => {
  const h = mount()
  await settle()
  h.paste('/tmp/beeps.wav')
  await settle()

  h.composer.actions.syncTokens('')
  await settle()

  expect(h.request).toHaveBeenCalledWith('image.detach', { path: '/tmp/beeps.wav', session_id: 'sess' })
  expect(h.composer.refs.tokensRef.current).toEqual([])
})

it('two clips with one basename get distinct chips; deleting one detaches only that clip', async () => {
  const h = mount()
  await settle()
  h.paste('/a/clip.mp4')
  await settle()
  h.paste('/b/clip.mp4')
  await settle()

  const labels = h.composer.refs.tokensRef.current.map(token => token.label)

  expect(new Set(labels).size).toBe(2)

  const [first, second] = h.composer.refs.tokensRef.current

  h.composer.actions.syncTokens(second!.label)
  await settle()

  const detached = h.request.mock.calls.filter(([method]) => method === 'image.detach').map(([, params]) => params.path)

  expect(detached).toEqual([first!.path])
  expect(h.composer.refs.tokensRef.current).toEqual([second])
})
