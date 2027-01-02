import { beforeEach, describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import type { Msg } from '../types.js'

const LINE = 'Saved: "Pay rent" · Left out: "Water plants"'
const ref = <T>(current: T) => ({ current })

const setup = () => {
  const transcript: Msg[] = []

  const onEvent = createGatewayEventHandler({
    composer: { dequeue: () => undefined, queueEditRef: ref(null), sendQueued: vi.fn(), setInput: vi.fn() },
    gateway: { gw: { request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
    session: {
      STARTUP_RESUME_ID: '',
      colsRef: ref(80),
      newSession: vi.fn(),
      resetSession: vi.fn(),
      resumeById: vi.fn(),
      setCatalog: vi.fn()
    },
    submission: { submitRef: ref(vi.fn()) },
    system: { bellOnComplete: false, sys: (text: string) => transcript.push({ role: 'system', text }) },
    transcript: { appendMessage: (msg: Msg) => transcript.push(msg), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  } as any)

  const emit = (type: string, payload: unknown, session_id = 'mine') => onEvent({ payload, session_id, type } as any)
  const lines = () => transcript.map(m => `${m.role}: ${m.text}`)

  return {
    emit,
    lines,
    outcome: (session_id?: string) => emit('status.update', { kind: 'schedule_outcome', text: LINE }, session_id)
  }
}

describe('schedule outcome', () => {
  beforeEach(() => {
    resetUiState()
    resetTurnState()
    turnController.fullReset()
    patchUiState({ sid: 'mine' })
  })

  it('writes one transcript line below the reply and nothing on the status bar or activity list', () => {
    const { emit, lines, outcome } = setup()

    emit('message.start', {})
    emit('message.delta', { text: 'Two ideas.' })
    outcome()
    outcome()
    outcome('another-session')
    expect(getUiState().status).not.toBe(LINE)
    expect(getTurnState().activity).toEqual([])
    emit('message.complete', { text: 'Two ideas.' })

    expect(lines()).toEqual(['assistant: Two ideas.', `system: ${LINE}`])

    // The next turn's identical outcome is news again; the last one is not repeated.
    emit('message.start', {})
    outcome()
    emit('message.complete', { text: 'Again.' })
    expect(lines().slice(2)).toEqual(['assistant: Again.', `system: ${LINE}`])
  })

  it('still writes the line when no completion follows it', () => {
    const { emit, lines, outcome } = setup()

    outcome()
    expect(lines()).toEqual([`system: ${LINE}`])

    emit('message.start', {})
    outcome()
    emit('error', { message: 'worker gone' })
    expect(lines().filter(line => line === `system: ${LINE}`)).toHaveLength(2)
  })
})
