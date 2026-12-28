import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useSubmission } from '../app/useSubmission.js'
import type { Msg } from '../types.js'

const WAIT = { timeout: 5000 }
let unmount = () => {}

afterEach(() => {
  unmount()
  resetUiState()
})

const openChat = (sid: string, storedSid = `stored-${sid}`) =>
  patchUiState({ busy: false, info: { model: 'test', stored_session_id: storedSid, skills: {}, tools: {} } as any, sid, status: 'ready' })

function mount() {
  const shells: ((value: unknown) => void)[] = []
  const transcript: Msg[] = []
  let submission!: ReturnType<typeof useSubmission>

  function Harness() {
    submission = useSubmission({
      appendMessage: (msg: Msg) => void transcript.push(msg),
      composerActions: { clearIn: vi.fn(), pushHistory: vi.fn() } as any,
      composerRefs: { queueEditRef: { current: null }, queueRef: { current: [] }, tokensRef: { current: [] } } as any,
      composerState: { completions: [], input: '', inputBuf: [], queuedDisplay: [] } as any,
      gw: { request: () => new Promise(resolve => shells.push(resolve)) } as any,
      setLastUserMsg: vi.fn(),
      slashRef: { current: () => true },
      submitRef: { current: () => {} },
      sys: (text: string) => void transcript.push({ role: 'system', text })
    })

    return <Text>ready</Text>
  }

  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 20 }) as any
  })

  unmount = () => instance.unmount()

  return { run: (line: string) => submission.dispatchSubmission(line), shells, texts: () => transcript.map(row => row.text), transcript }
}

it('leaves busy to the running turn, and still settles an idle chat', async () => {
  openChat('busy')
  const chat = mount()

  // Idle chat: the line itself is what the chat is busy with.
  chat.run('!echo one')
  expect(getUiState().busy).toBe(true)
  chat.shells[0]!({ code: 0, stdout: 'one' })
  await expect.poll(() => getUiState().busy, WAIT).toBe(false)

  // Typed while a reply streams.
  patchUiState({ busy: true, status: 'running…' })
  chat.run('!echo two')
  chat.shells[1]!({ code: 0, stdout: 'two' })
  await expect.poll(chat.texts, WAIT).toContain('two')
  await new Promise(resolve => setImmediate(resolve))
  expect(getUiState()).toMatchObject({ busy: true, status: 'running…' })

  // Typed in an idle chat, then a turn starts before the line ends.
  patchUiState({ busy: false, status: 'ready' })
  chat.run('!echo three')
  patchUiState({ busy: true, status: 'running…' })
  chat.shells[2]!({ code: 0, stdout: 'three' })
  await expect.poll(chat.texts, WAIT).toContain('three')
  await new Promise(resolve => setImmediate(resolve))
  expect(getUiState().busy).toBe(true)
})

it('keeps a line and its output in the chat it was typed in, until the next turn', async () => {
  openChat('a')
  const chat = mount()

  const leaveFor = (sid: string, storedSid?: string) => {
    patchUiState({ info: null, sid: null })
    chat.transcript.length = 0
    openChat(sid, storedSid)
  }

  chat.run('!sleep 5; echo late')
  leaveFor('b')
  patchUiState({ busy: true })
  chat.shells[0]!({ code: 3, stdout: 'late' })
  await new Promise(resolve => setImmediate(resolve))
  expect(chat.texts()).toEqual([])
  expect(getUiState().busy).toBe(true)

  // A resumed chat gets a new live id over the same stored conversation.
  leaveFor('a2', 'stored-a')
  expect(chat.texts()).toEqual(['!sleep 5; echo late', 'late', 'exit 3'])
  leaveFor('b')
  expect(chat.texts()).toEqual([])

  // Reopened while a line still runs: the command is there and its output follows.
  leaveFor('a')
  turnController.startMessage()
  patchUiState({ busy: false })
  chat.run('!sleep 5; echo later')
  leaveFor('b')
  leaveFor('a')
  expect(chat.texts()).toEqual(['!sleep 5; echo later'])
  chat.shells[1]!({ code: 0, stdout: 'later' })
  await expect.poll(chat.texts, WAIT).toEqual(['!sleep 5; echo later', 'later'])

  // The gateway can hold the switch back until the line ended: it was done before the chat was left.
  leaveFor('b')
  leaveFor('a')
  expect(chat.texts()).toEqual(['!sleep 5; echo later', 'later'])
})
