// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $agentNotificationPolicies, setAgentNotificationPolicy } from './agent-sidebar-preferences'
import {
  dispatchNativeNotification,
  NATIVE_NOTIFICATION_KINDS,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from './native-notifications'
import { __resetNativeNotifyBaselineForTests } from './notify-baseline'
import { setActiveSessionId, setSessionOwnerHint } from './session'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop
const notify = vi.fn().mockResolvedValue(true)
let counter = 0

/** A fresh session owned by `profile` on `connectionId`, active, with the app in the background. */
function sessionOf(connectionId: string, profile: string): string {
  counter += 1
  const id = `policy-session-${counter}`
  setSessionOwnerHint(id, { connectionId, profile })
  setActiveSessionId(id)

  return id
}

const fires = (kind: 'approval' | 'input' | 'turnDone' | 'turnError', sessionId: string) =>
  dispatchNativeNotification({ kind, sessionId, title: kind })

beforeEach(() => {
  notify.mockClear()
  desktopWindow.hermesDesktop = { notify } as unknown as Window['hermesDesktop']
  setNativeNotifyEnabled(true)

  for (const kind of NATIVE_NOTIFICATION_KINDS) {
    setNativeNotifyKind(kind, true)
  }

  // Away from the app, so every kind would fire for the active session.
  Object.defineProperty(document, 'hidden', { configurable: true, value: true })
  __resetNativeNotifyBaselineForTests()
})

afterEach(() => {
  $agentNotificationPolicies.set({})
  desktopWindow.hermesDesktop = initialHermesDesktop
})

describe('per-agent notification level', () => {
  it("'needs-you' keeps blocking prompts and failures and drops completions", () => {
    setAgentNotificationPolicy({ connectionId: 'local', profile: 'scribe' }, { level: 'needs-you' })
    const sid = sessionOf('local', 'scribe')

    expect(fires('turnDone', sid)).toBe(false)
    expect(fires('approval', sid)).toBe(true)
    expect(fires('input', sid)).toBe(true)
    expect(fires('turnError', sid)).toBe(true)
  })

  it("'off' silences routine kinds but not approvals unless blockers are muted, and only on that machine", () => {
    setAgentNotificationPolicy({ connectionId: 'local', profile: 'scribe' }, { level: 'off' })
    const sid = sessionOf('local', 'scribe')

    expect(fires('turnDone', sid)).toBe(false)
    expect(fires('turnError', sid)).toBe(false)
    expect(fires('approval', sid)).toBe(true)

    // The same-named agent on another machine keeps alerting.
    expect(fires('turnDone', sessionOf('cloud', 'scribe'))).toBe(true)

    setAgentNotificationPolicy({ connectionId: null, profile: 'scribe' }, { muteBlockers: true })
    const muted = sessionOf('local', 'scribe')

    expect(fires('approval', muted)).toBe(false)
    expect(fires('input', muted)).toBe(false)
  })
})
