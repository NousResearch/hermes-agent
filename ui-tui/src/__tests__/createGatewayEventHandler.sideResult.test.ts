import { beforeEach, describe, expect, it, vi } from 'vitest'

import { resetConnectionOperationsForTests } from '../app/connectionOperationStore.js'
import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { resetOverlayState } from '../app/overlayStore.js'
import { resetServerRequestsForTests } from '../app/serverRequestStore.js'
import { turnController } from '../app/turnController.js'
import { resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import type { Msg } from '../types.js'

// Split out of createGatewayEventHandler.test.ts (file-size budget); the mock,
// ctx builder and beforeEach are duplicated from there unchanged.
const openExternalUrlMock = vi.fn((_url: string) => true)
vi.mock('../lib/openExternalUrl.js', () => ({
  openExternalUrl: (url: string) => openExternalUrlMock(url)
}))

const ref = <T>(current: T) => ({ current })

const buildCtx = (appended: Msg[], sys = vi.fn()) =>
  ({
    composer: {
      dequeue: () => undefined,
      queueEditRef: ref<null | number>(null),
      sendQueued: vi.fn(),
      setInput: vi.fn()
    },
    gateway: {
      gw: { request: vi.fn(async () => null) },
      rpc: vi.fn(async () => null)
    },
    session: {
      STARTUP_RESUME_ID: '',
      colsRef: ref(80),
      newSession: vi.fn(),
      resetSession: vi.fn(),
      resumeById: vi.fn(),
      setCatalog: vi.fn()
    },
    submission: {
      submitRef: { current: vi.fn() }
    },
    system: {
      bellOnComplete: false,
      sys
    },
    transcript: {
      appendMessage: (msg: Msg) => appended.push(msg),
      panel: (title: string, sections: any[]) =>
        appended.push({ kind: 'panel', panelData: { sections, title }, role: 'system', text: '' }),
      setHistoryItems: vi.fn()
    },
    voice: {
      setProcessing: vi.fn(),
      setRecording: vi.fn(),
      setVoiceEnabled: vi.fn()
    }
  }) as any

describe('createGatewayEventHandler', () => {
  beforeEach(() => {
    resetOverlayState()
    resetUiState()
    resetTurnState()
    resetServerRequestsForTests()
    resetConnectionOperationsForTests()
    turnController.fullReset()
    patchUiState({ showReasoning: true })
  })

  // ── Side results (/bg, /btw) ──────────────────────────────────────────
  describe('side results', () => {
    it('marks /bg and /btw completions as expanded so their bodies render open', () => {
      const sys = vi.fn()
      const onEvent = createGatewayEventHandler(buildCtx([], sys))

      onEvent({ payload: { task_id: 'bg_1', text: 'background answer body' }, type: 'background.complete' } as any)
      onEvent({
        payload: { question: 'why?', task_id: 'btw_1', text: 'side answer body' },
        type: 'btw.complete'
      } as any)

      expect(sys.mock.calls).toEqual([
        ['[bg bg_1] background answer body', { expanded: true }],
        ['[btw "why?"] side answer body', { expanded: true }]
      ])
    })

    it('emits nothing for completions without a payload', () => {
      const sys = vi.fn()
      const onEvent = createGatewayEventHandler(buildCtx([], sys))

      onEvent({ payload: undefined, type: 'background.complete' } as any)
      onEvent({ payload: undefined, type: 'btw.complete' } as any)

      expect(sys).not.toHaveBeenCalled()
    })
  })
})
