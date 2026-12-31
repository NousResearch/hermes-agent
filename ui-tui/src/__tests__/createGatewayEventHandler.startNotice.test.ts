import { canonicalEvent } from '@hermes/shared/gateway-canonical'
import { beforeEach, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { resetBubbleLedger } from '../app/pendingBubbles.js'
import { turnController } from '../app/turnController.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { toTranscriptMessages } from '../domain/messages.js'

const ref = <T>(current: T) => ({ current })

const mount = () => {
  const appendMessage = vi.fn()

  const onEvent = createGatewayEventHandler({
    composer: { dequeue: () => undefined, queueEditRef: ref<null | number>(null), sendQueued: vi.fn(), setInput: vi.fn() },
    gateway: { gw: { request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
    session: { STARTUP_RESUME_ID: '', colsRef: ref(80), newSession: vi.fn(), resetSession: vi.fn(), resumeById: vi.fn(), setCatalog: vi.fn() },
    submission: { submitRef: ref(vi.fn()) },
    system: { bellOnComplete: false, sys: vi.fn() },
    transcript: { appendMessage, panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  } as any)

  // `SessionAuthority._stamp_claim`: the claim's `message.start`, then the pending list with its row started.
  const pending = (admission_id: string, text: string, status: string) => onEvent(canonicalEvent({
    type: 'session.info', session_id: 'sess-1',
    payload: { pending: [{ admission_id, input_id: `in-${admission_id}`, text, status, automation: true, ref: {} }], running: true }
  } as any) as any)

  const start = (admission_id: string, payload: Record<string, unknown>) =>
    onEvent({ admission_id, payload, session_id: 'sess-1', type: 'message.start' } as any)

  return { pending, shown: () => appendMessage.mock.calls.map(([msg]) => msg), start }
}

beforeEach(() => {
  resetUiState()
  resetBubbleLedger()
  turnController.fullReset()
  patchUiState({ info: { model: 'm' } as any, sid: 'sess-1' })
})

it.each([
  ['process_complete', 'Background Process Finished: npm run build'],
  ['async_delegation_complete', 'Background Agent Work Finished'],
  ['internal_notification', 'Kanban task finished']
])('a turn a background result starts shows the %s card a resume shows, never the model text as a prompt', (display_kind, display_text) => {
  const text = '[IMPORTANT: Background process proc_1 completed normally (exit code 0).]'
  const { pending, shown, start } = mount()

  pending('adm-1', text, 'queued')
  start('adm-1', { display_kind, display_text, text })
  pending('adm-1', text, 'started')
  start('adm-1', { display_kind, display_text, text }) // a re-sent frame of the same turn

  expect(shown()).toEqual(toTranscriptMessages([
    { display_kind, display_metadata: { display_text, presentation: 'notice' }, role: 'user', text }
  ]))
  expect(shown().some(msg => msg.role === 'user')).toBe(false)
})

it('a queued prompt someone typed still gets its bubble when its turn starts', () => {
  const { pending, shown, start } = mount()

  pending('adm-2', 'and the tests?', 'queued')
  start('adm-2', { user_text: 'and the tests?' })
  pending('adm-2', 'and the tests?', 'started')

  expect(shown()).toEqual([{ role: 'user', text: 'and the tests?' }])
})
