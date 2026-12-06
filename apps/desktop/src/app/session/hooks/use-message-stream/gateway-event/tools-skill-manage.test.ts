// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { handleToolEvent } from './tools'
import type { GatewayEventContext } from './types'

const noteSkillManageComplete = vi.hoisted(() => vi.fn(async () => undefined))

vi.mock('@/store/ia-sticking', () => ({ noteSkillManageComplete }))

function skillManageComplete(fromActiveSource: boolean, replayed = false): GatewayEventContext {
  const payload = {
    args: { action: 'create', name: 'weekly-summary' },
    name: 'skill_manage',
    result: { success: true }
  }

  return {
    deps: {},
    event: { payload, replayed, session_id: '', type: 'tool.complete' },
    explicitSid: '',
    fromActiveSource: () => fromActiveSource,
    isActiveEvent: false,
    occurredAt: 0,
    payload,
    scheduleConfigRefresh: vi.fn(),
    sessionId: null
  } as unknown as GatewayEventContext
}

describe('a finished skill_manage call', () => {
  afterEach(() => noteSkillManageComplete.mockClear())

  it('counts toward the first skill only from the focused profile’s live stream', () => {
    expect(handleToolEvent(skillManageComplete(false))).toBe(true)
    handleToolEvent(skillManageComplete(true, true))
    expect(noteSkillManageComplete).not.toHaveBeenCalled()

    handleToolEvent(skillManageComplete(true))
    expect(noteSkillManageComplete).toHaveBeenCalledOnce()
  })
})
