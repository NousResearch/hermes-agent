// @vitest-environment jsdom
// A full disk is ONE problem behind N failing sessions and subagents. These
// specs pin the two halves of that: the toast and the OS notification collapse
// per backend, and a failed turn is never announced as "Hermes finished".
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import {
  __resetTrackedDesktopChatSessionsForTests,
  noteDesktopChatSession,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from '@/store/native-notifications'
import { $notifications, clearNotifications, diskFullNotificationKey } from '@/store/notifications'
import { __resetNativeNotifyBaselineForTests } from '@/store/notify-baseline'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, setActiveSessionId } from '@/store/session'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const ACTIVE = 'disk-full-active'
const BACKEND_PROFILE = 'disk-test'
const DISK_FULL_TEXT = 'sqlite3.OperationalError: database or disk is full'

const nativeNotify = vi.fn<(payload: Record<string, unknown>) => Promise<boolean>>(async () => true)
const initialProfile = $activeGatewayProfile.get()
const initialConnection = $connection.get()

function setBackend(connectionId: string): void {
  $connection.set({ connectionId, mode: 'local' } as unknown as HermesConnection)
}

function failingSessions(prefix: string, count = 24): string[] {
  return Array.from({ length: count }, (_, index) => `${prefix}-${index}`)
}

function mountStream(connectionId: string): MessageStreamHarness {
  setBackend(connectionId)

  return renderMessageStream(ACTIVE, { activeGatewayProfile: BACKEND_PROFILE })
}

beforeEach(() => {
  nativeNotify.mockClear()
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { logLine: vi.fn(), notify: nativeNotify },
    writable: true
  })
  Object.defineProperty(window.document, 'hidden', { configurable: true, value: true })
  Object.defineProperty(window.document, 'hasFocus', { configurable: true, value: () => false })
  setNativeNotifyEnabled(true)
  setNativeNotifyKind('turnDone', true)
  setNativeNotifyKind('turnError', true)
  __resetNativeNotifyBaselineForTests()
  __resetTrackedDesktopChatSessionsForTests()
  clearNotifications()
  setActiveSessionId(ACTIVE)
  $activeGatewayProfile.set(BACKEND_PROFILE)
})

afterEach(() => {
  cleanup()
  clearNotifications()
  __resetTrackedDesktopChatSessionsForTests()
  $activeGatewayProfile.set(initialProfile)
  $connection.set(initialConnection)
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('disk-full failures across many sessions', () => {
  it('collapses terminal failures into one toast and one OS alert, and never says the turn finished', () => {
    const sessions = failingSessions('terminal-fail')
    // A distinct backend per spec: the renderer's per-key claim outlives one test.
    const stream = mountStream('disk-full-terminal')

    for (const sessionId of sessions) {
      noteDesktopChatSession(sessionId)
    }

    act(() => {
      for (const sessionId of sessions) {
        stream.handleEvent({
          payload: { error: DISK_FULL_TEXT, status: 'error', text: '' },
          session_id: sessionId,
          type: 'message.complete'
        })
      }
    })

    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0]).toMatchObject({
      id: diskFullNotificationKey('disk-full-terminal', BACKEND_PROFILE),
      message: en.notifications.errors.diskFull
    })

    expect(nativeNotify).toHaveBeenCalledTimes(1)
    expect(nativeNotify.mock.calls[0][0]).toMatchObject({
      coalesceKey: diskFullNotificationKey('disk-full-terminal', BACKEND_PROFILE),
      coalesceTtlMs: 30_000,
      kind: 'turnError'
    })
    expect(nativeNotify.mock.calls.some(([payload]) => payload.kind === 'turnDone')).toBe(false)
  })

  it('collapses terminal failures whose structured error_surface says disk_full, whatever the wording', () => {
    const sessions = failingSessions('structured-fail')
    const backend = 'disk-full-structured'
    // A localized refusal the English regexes cannot read: only the gateway's
    // `error_surface.code` names the disk.
    const OPAQUE_DISK_FULL = 'Schreiben fehlgeschlagen: kein Speicherplatz verfügbar'
    const stream = mountStream(backend)

    for (const sessionId of sessions) {
      noteDesktopChatSession(sessionId)
    }

    act(() => {
      for (const sessionId of sessions) {
        stream.handleEvent({
          payload: {
            error: OPAQUE_DISK_FULL,
            error_surface: { code: 'disk_full', layer: 'disk', retryable: false },
            status: 'error',
            text: ''
          },
          session_id: sessionId,
          type: 'message.complete'
        })
      }
    })

    const expectedKey = diskFullNotificationKey(backend, BACKEND_PROFILE)
    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0]).toMatchObject({ id: expectedKey, title: en.notifications.errors.diskFull })
    expect(nativeNotify).toHaveBeenCalledTimes(1)
    expect(nativeNotify.mock.calls[0][0]).toMatchObject({
      coalesceKey: expectedKey,
      coalesceTtlMs: 30_000,
      kind: 'turnError'
    })
    expect(nativeNotify.mock.calls.some(([payload]) => payload.kind === 'turnDone')).toBe(false)
  })

  it('collapses gateway error frames for the same full disk the same way', () => {
    const sessions = failingSessions('gateway-error')
    const stream = mountStream('disk-full-gateway')

    for (const sessionId of sessions) {
      noteDesktopChatSession(sessionId)
    }

    act(() => {
      for (const sessionId of sessions) {
        stream.handleEvent({
          connectionId: 'disk-full-gateway',
          payload: { message: DISK_FULL_TEXT },
          session_id: sessionId,
          type: 'error'
        })
      }
    })

    const expectedKey = diskFullNotificationKey('disk-full-gateway', BACKEND_PROFILE)
    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0]?.id).toBe(expectedKey)
    expect(nativeNotify).toHaveBeenCalledTimes(1)
    expect(nativeNotify.mock.calls[0][0]).toMatchObject({ coalesceKey: expectedKey, kind: 'turnError' })
    expect(nativeNotify.mock.calls.some(([payload]) => payload.kind === 'turnDone')).toBe(false)
  })

  it('still announces a healthy turn as finished', () => {
    const sessionId = 'disk-full-healthy'
    const stream = mountStream('disk-full-healthy')
    noteDesktopChatSession(sessionId)

    act(() => {
      stream.handleEvent({ payload: {}, session_id: sessionId, type: 'message.start' })
      stream.handleEvent({
        payload: { status: 'complete', text: 'all done' },
        session_id: sessionId,
        type: 'message.complete'
      })
    })

    expect(nativeNotify).toHaveBeenCalledTimes(1)
    expect(nativeNotify.mock.calls[0][0]).toMatchObject({ kind: 'turnDone', sessionId })
    expect($notifications.get()).toHaveLength(0)
  })
})
