import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { setInputSelection } from '../app/inputSelectionStore.js'
import { resetOverlayState } from '../app/overlayStore.js'
import { captureDestination } from '../app/submissionDestination.js'
import { turnController } from '../app/turnController.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { useInputHandlers } from '../app/useInputHandlers.js'
import { useSubmission } from '../app/useSubmission.js'
import { stageImagePath } from '../lib/imageAttachments.js'

vi.mock('@hermes/shared/prompt-history', () => {
  const entries: string[] = []

  const append = (text: string) => (entries.at(-1) === text ? entries.length : entries.push(text)) - 1

  return { append, load: () => entries, position: (index: number) => index }
})
vi.mock('../lib/imageAttachments.js', () => ({ stageClipboardImage: vi.fn(), stageImagePath: vi.fn() }))

const UP = '\x1b[A'
const DOWN = '\x1b[B'
const image = (name: string) => ({ mime: 'image/png', path: `/cache/${name}.png` })
const chatInfo = (sid: string) => ({ info: { execution_generation: 1, stored_session_id: sid } as any, sid })
let home = ''
let unmount = () => {}

const settle = async () => {
  for (let i = 0; i < 8; i++) {
    await new Promise(resolve => setImmediate(resolve))
  }
}

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), 'stopped-image-'))
  vi.stubEnv('HERMES_HOME', home)
  resetUiState()
  resetOverlayState()
  turnController.fullReset()
  vi.mocked(stageImagePath).mockImplementation(async path => ({ ...image(path.slice(1, -4)), name: path }) as any)
  patchUiState({ gatewayConnected: true, ...chatInfo('A') })
})

afterEach(() => {
  unmount()
  vi.unstubAllEnvs()
  resetUiState()
  rmSync(home, { force: true, recursive: true })
})

/** The real composer, submit and key-handling hooks over a gateway that accepts every prompt. */
function mount() {
  const prompts: Array<{ attachments?: unknown; text: string }> = []
  const ids: string[] = []

  const gw = {
    isCanonical: true,
    request: vi.fn(async (method: string, params: any) => {
      if (method !== 'prompt.submit') {
        return { execution_generation: 1, execution_state: 'running' }
      }

      prompts.push({ attachments: params.attachments, text: params.text })
      ids.push(params.submission_id)
      const { profileHome, storedSid } = captureDestination()

      return { input_id: params.submission_id, status: 'started', target_profile_home: profileHome, target_session_id: storedSid }
    })
  } as any

  const deps = { appendMessage: vi.fn(), sys: vi.fn() }
  const submitRef = { current: vi.fn() }
  const stdin = Object.assign(new PassThrough(), { isTTY: true, ref: vi.fn(), setRawMode: vi.fn(), unref: vi.fn() })
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  let composer!: ReturnType<typeof useComposerState>
  let submission!: ReturnType<typeof useSubmission>

  function Harness() {
    composer = useComposerState({ gw, submitRef, sys: deps.sys } as any)
    submission = useSubmission({
      ...deps,
      composerActions: composer.actions,
      composerRefs: composer.refs,
      composerState: composer.state,
      gw,
      setLastUserMsg: () => {},
      slashRef: { current: () => true },
      submitRef
    } as any)

    useInputHandlers({
      actions: deps,
      composer,
      gateway: { gw },
      terminal: { hasSelection: false, scrollRef: { current: null }, scrollWithSelection: vi.fn(), stdout },
      voice: { recordKey: 'ctrl+b' },
      wheelStep: 3
    } as any)

    return <Text>composer</Text>
  }

  const instance = renderSync(<Harness />, { patchConsole: false, stdin: stdin as any, stdout: stdout as any })
  unmount = () => instance.unmount()

  return {
    clearTokens: () => composer.actions.setComposerTokens([]),
    ids,
    prompts,
    input: () => composer.state.input,
    key: async (sequence: string) => {
      setInputSelection({ end: 0, start: 0 } as any)
      stdin.write(sequence)
      await settle()
    },
    send: async (text: string, picture?: string) => {
      composer.actions.setInput(text)

      if (picture) {
        await composer.actions.attachImagePath(`/${picture}.png`)
      }

      await settle()
      submission.dispatchSubmission(composer.state.input)
      await settle()
    },
    sendComposer: async () => {
      submission.dispatchSubmission(composer.state.input)
      await settle()
    },
    stop: async () => {
      await turnController.interruptTurn({ ...deps, gw, sid: getUiState().sid! }, { userStop: true })
      turnController.recordMessageComplete({ status: 'interrupted', text: '' } as any)
      await settle()
    },
    type: (text: string, picture: string) => {
      composer.actions.setInput(text)

      return composer.actions.attachImagePath(`/${picture}.png`)
    }
  }
}

it('Up after a stop brings the message back with its image, which is sent once', async () => {
  const chat = mount()

  await chat.send('look here', 'a')
  await chat.stop()
  await chat.key(UP)
  expect(chat.input()).toContain('look here')
  expect(chat.input()).toContain('[[ Image 1 ]]')

  await chat.sendComposer()
  expect(chat.prompts.at(-1)).toEqual({ attachments: [image('a')], text: 'look here' })

  // That turn finishes by itself: the prompt in history is text again.
  turnController.recordMessageComplete({ status: 'complete', text: 'done' } as any)
  await settle()
  await chat.key(UP)
  expect(chat.input()).toBe('look here')
})

it('the image stays with its message: not in another chat, not mixed into the draft being written', async () => {
  const chat = mount()

  await chat.send('look here', 'a')
  await chat.stop()

  // Another chat recalls the shared prompt history as text.
  patchUiState(chatInfo('B'))
  await settle()
  await chat.key(UP)
  expect(chat.input()).toBe('look here')
  await chat.key(DOWN)

  // Back in its own chat, over a draft that has an `[[ Image 1 ]]` of its own.
  patchUiState(chatInfo('A'))
  await chat.type('new draft', 'b')
  await settle()
  await chat.key(UP)
  expect(chat.input()).toContain('look here')
  await chat.key(DOWN)
  expect(chat.input()).toContain('new draft')
  await chat.sendComposer()
  expect(chat.prompts.at(-1)).toEqual({ attachments: [image('b')], text: 'new draft' })
})

it('a draft image does not follow its text into another chat', async () => {
  const chat = mount()
  await chat.type('new draft', 'a')
  await settle()
  await chat.key(UP)
  patchUiState(chatInfo('B'))
  chat.clearTokens() // as every chat switch does
  await settle()
  await chat.key(DOWN)
  await chat.sendComposer()
  expect(chat.prompts.at(-1)?.attachments).toBeUndefined()
})

it('a message stopped after a visit to another live chat still has its image', async () => {
  const chat = mount()
  await chat.send('look here', 'a')
  patchUiState({ ...chatInfo('B'), busy: false })
  await chat.send('hello')
  patchUiState({ ...chatInfo('A'), busy: true })
  await chat.stop()
  await chat.key(UP)
  await chat.key(UP)
  await chat.sendComposer()
  expect(chat.prompts.at(-1)).toEqual({ attachments: [image('a')], text: 'look here' })
})

/** Queued messages (caption, picture); the ones numbered in `started` make up the turn the user then stops. */
async function stopQueued(messages: Array<[string, string?]>, started: number[]) {
  const chat = mount()
  patchUiState({ busyInputMode: 'queue' })
  await chat.send('something long')

  for (const [caption, picture] of messages) {
    await chat.send(caption, picture)
  }

  turnController.recordMessageComplete({ status: 'complete', text: 'done' } as any)
  turnController.interrupted = false
  patchUiState({ busy: true })
  turnController.startedOn(started.map(n => chat.ids[n]!))
  await chat.stop()
  await chat.key(UP)

  return chat
}

it('of two queued messages with the same caption, Up restores the image of the one that was stopped', async () => {
  const chat = await stopQueued([['describe', 'first'], ['describe', 'second']], [1])
  await chat.sendComposer()
  expect(chat.prompts.at(-1)).toEqual({ attachments: [image('first')], text: 'describe' })
})

it('a stopped image stays with its own history entry when a later message has the same words', async () => {
  const chat = await stopQueued([['describe', 'first'], ['compare'], ['describe', 'second']], [1])
  expect(chat.input()).toBe('describe')
  await chat.key(UP)
  expect(chat.input()).toBe('compare')
  await chat.key(UP)
  await chat.sendComposer()
  expect(chat.prompts.at(-1)).toEqual({ attachments: [image('first')], text: 'describe' })
})

it('queued messages that ran as one turn each come back with their own image', async () => {
  const chat = await stopQueued([['this one', 'first'], ['that one', 'second']], [1, 2])
  expect(chat.input()).toContain('that one')
  await chat.key(UP)
  await chat.sendComposer()
  expect(chat.prompts.at(-1)).toEqual({ attachments: [image('first')], text: 'this one' })
})
