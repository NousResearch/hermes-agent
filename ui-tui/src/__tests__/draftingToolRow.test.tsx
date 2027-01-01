import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { StreamingAssistant } from '../components/streamingAssistant.js'

const ref = <T,>(current: T) => ({ current })

const ctx = {
  composer: { dequeue: () => undefined, queueEditRef: ref(null), sendQueued: vi.fn(), setInput: vi.fn() },
  gateway: { gw: { request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
  session: { STARTUP_RESUME_ID: '', colsRef: ref(80), newSession: vi.fn(), resumeById: vi.fn(), setCatalog: vi.fn() },
  submission: { submitRef: ref(vi.fn()) },
  system: { bellOnComplete: false, sys: vi.fn() },
  transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
  voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
} as any

const screen = () => {
  const stream = (options: object) => Object.assign(new PassThrough(), { isTTY: false, ...options }) as any
  const stdout = stream({ columns: 80, rows: 20 })

  const app = renderSync(
    <StreamingAssistant
      cols={80}
      detailsMode="collapsed"
      detailsModeCommandOverride={false}
      progress={{ showProgressArea: true }}
    />,
    { patchConsole: false, stderr: stream({}), stdin: stream({}), stdout }
  )

  app.unmount()
  app.cleanup()

  return stripAnsi(String(stdout.read() ?? ''))
}

it('draws the call being written, with what it is about once that is known', () => {
  resetTurnState()
  turnController.fullReset()
  const onEvent = createGatewayEventHandler(ctx)

  onEvent({ payload: {}, type: 'message.start' } as any)
  onEvent({ payload: { name: 'write_file' }, type: 'tool.generating' } as any)
  expect(screen()).toContain('Write File')

  onEvent({ payload: { detail: 'my_report.md', name: 'write_file' }, type: 'tool.generating' } as any)
  expect(screen()).toContain('Write File("my_report.md")')

  // A quiet provider is still writing it.
  onEvent({ payload: { text: 'Waiting for the provider…' }, type: 'thinking.delta' } as any)
  expect(screen()).toContain('Write File("my_report.md")')

  // A call dropped while it was being written leaves no row behind, nor does a written one that asks first.
  onEvent({ payload: { text: 'On second thought' }, type: 'reasoning.delta' } as any)
  expect(getTurnState().turnTrail).toEqual([])

  onEvent({ payload: { name: 'write_file' }, type: 'tool.generating' } as any)
  onEvent({
    payload: { command: 'write', execution_generation: 1, prompt_id: 'p1' },
    session_id: 's1',
    type: 'approval.request'
  } as any)
  expect(getTurnState().turnTrail).toEqual([])
})
