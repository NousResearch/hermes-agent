import { beforeEach, describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import {
  migrateModelSwitchWarnings,
  rememberModelSwitchWarning,
  restoreModelSwitchWarnings
} from '../app/modelSwitchWarnings.js'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import type { Msg } from '../types.js'

const ref = <T>(current: T) => ({ current })

const buildCtx = (appended: Msg[]) =>
  ({
    composer: {
      dequeue: () => undefined,
      queueEditRef: ref<null | number>(null),
      sendQueued: vi.fn(),
      setInput: vi.fn()
    },
    gateway: { gw: { request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
    session: {
      STARTUP_RESUME_ID: '',
      colsRef: ref(80),
      newSession: vi.fn(),
      resetSession: vi.fn(),
      resumeById: vi.fn(),
      setCatalog: vi.fn()
    },
    submission: { submitRef: { current: vi.fn() } },
    system: { bellOnComplete: false, sys: vi.fn() },
    transcript: { appendMessage: (msg: Msg) => appended.push(msg), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  }) as any

const warningEvent = (session: string, text: string, extra: Record<string, unknown> = {}) =>
  ({
    payload: { kind: 'model-switch-warning', text, timestamp: 451.5 },
    session_id: session,
    type: 'status.update',
    ...extra
  }) as any

describe('model-switch warning events', () => {
  beforeEach(() => {
    resetUiState()
    resetTurnState()
    resetOverlayState()
    turnController.fullReset()
  })

  it('appends the full warning at its event time to the focused session only, leaving the turn alone', () => {
    const appended: Msg[] = []
    const ctx = buildCtx(appended)
    patchUiState({ sid: 'focused', storedSid: 'focused-stored' })
    const onEvent = createGatewayEventHandler(ctx)
    onEvent({ payload: {}, session_id: 'focused', type: 'message.start' } as any)
    const ui = getUiState()
    const turn = getTurnState()
    const overlay = getOverlayState()

    const text =
      'PROVIDER AUTOMATICALLY CHANGED: openai-codex -> openrouter. Additional costs may apply.\n\n' +
      'Catalog validation notice. Keep <b>literal markup</b> and \u001b[31mcontrol text\u001b[0m.\n'

    expect(ui.busy).toBe(true)
    onEvent(warningEvent('other', text))
    expect(appended).toEqual([])
    onEvent(warningEvent('focused', text))

    expect(appended).toEqual([{ createdAt: 451.5, role: 'system', text: `warning: ${text}` }])
    expect(ctx.system.sys).not.toHaveBeenCalled()
    expect(getUiState()).toEqual(ui)
    expect(getTurnState()).toEqual(turn)
    expect(getOverlayState()).toEqual(overlay)
  })

  it('never assigns a late or unscoped warning to an unrelated transcript', () => {
    const appended: Msg[] = []
    const onEvent = createGatewayEventHandler(buildCtx(appended))

    onEvent(warningEvent('previous', 'Late event during detach.'))
    patchUiState({ sid: 'next', storedSid: 'next-stored' })
    onEvent(warningEvent('', 'No event owner.', { session_id: undefined }))

    expect(appended).toEqual([])
    expect(restoreModelSwitchWarnings('next-stored', [])).toEqual([])
  })

  it('appends one row per replay occurrence', () => {
    const appended: Msg[] = []
    patchUiState({ sid: 'replayed', storedSid: 'replayed-stored' })
    const onEvent = createGatewayEventHandler(buildCtx(appended))

    onEvent(warningEvent('replayed', 'Same notice.', { replay_epoch: 'epoch', seq: 7 }))
    onEvent(warningEvent('replayed', 'Same notice.', { replay_epoch: 'epoch', seq: 7 }))
    expect(appended).toHaveLength(1)

    onEvent(warningEvent('replayed', 'Same notice.', { replay_epoch: 'epoch', seq: 8 }))
    expect(appended).toHaveLength(2)
  })
})

describe('model-switch warning cache', () => {
  it('restores a warning at its time and leaves a stored row that already represents it', () => {
    rememberModelSwitchWarning('restore-session', 'provider changed', 2.5, 'epoch:1')
    const stored: Msg[] = [
      { createdAt: 1, role: 'user', text: 'prompt' },
      { createdAt: 3, role: 'assistant', text: 'reply' }
    ]

    expect(restoreModelSwitchWarnings('restore-session', stored)).toEqual([
      stored[0],
      { createdAt: 2.5, role: 'system', text: 'warning: provider changed' },
      stored[1]
    ])

    const represented: Msg[] = [
      stored[0],
      { createdAt: 2.5, role: 'system', text: 'warning: provider changed' },
      stored[1]
    ]

    expect(restoreModelSwitchWarnings('restore-session', represented)).toEqual(represented)
  })

  it('migrates warnings when compression rotates the stored session key', () => {
    rememberModelSwitchWarning('before-compression', 'provider changed', 100, 'epoch:1')

    migrateModelSwitchWarnings('before-compression', 'after-compression')

    expect(restoreModelSwitchWarnings('before-compression', [])).toEqual([])
    expect(restoreModelSwitchWarnings('after-compression', [])).toEqual([
      { createdAt: 100, role: 'system', text: 'warning: provider changed' }
    ])
  })

  it('deduplicates an occurrence while merging rotated session keys', () => {
    rememberModelSwitchWarning('rotation-source', 'same warning', 100, 'epoch:2')
    rememberModelSwitchWarning('rotation-target', 'same warning', 100, 'epoch:2')

    migrateModelSwitchWarnings('rotation-source', 'rotation-target')

    expect(restoreModelSwitchWarnings('rotation-target', [])).toHaveLength(1)
  })

  it('keeps the successor newest warning when a rotated session is bounded', () => {
    for (let index = 0; index < 64; index += 1) {
      rememberModelSwitchWarning('full-predecessor', `old-${index}`, index, `old:${index}`)
    }

    rememberModelSwitchWarning('new-successor', 'newest', 1000, 'new:1')

    migrateModelSwitchWarnings('full-predecessor', 'new-successor')

    const restored = restoreModelSwitchWarnings('new-successor', [])
    expect(restored).toHaveLength(64)
    expect(restored.some(row => row.text === 'warning: old-0')).toBe(false)
    expect(restored.some(row => row.text === 'warning: newest')).toBe(true)
  })

  it('bounds retained session keys and warnings per session', () => {
    for (let index = 0; index < 70; index += 1) {
      rememberModelSwitchWarning(`session-${index}`, `warning-${index}`, index, `session-epoch:${index}`)
    }

    expect(restoreModelSwitchWarnings('session-0', [])).toEqual([])
    expect(restoreModelSwitchWarnings('session-69', [])).toHaveLength(1)

    for (let index = 0; index < 65; index += 1) {
      rememberModelSwitchWarning('bounded-session', `warning-${index}`, index, `epoch:${index}`)
    }

    const restored = restoreModelSwitchWarnings('bounded-session', [])
    expect(restored).toHaveLength(64)
    expect(restored.some(row => row.text === 'warning: warning-0')).toBe(false)
    expect(restored.some(row => row.text === 'warning: warning-64')).toBe(true)
  })
})
