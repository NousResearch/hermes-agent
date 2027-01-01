import { afterEach, describe, expect, it, vi } from 'vitest'

import { $backgroundRunningSessionIds, $backgroundStatusBySession } from './composer-status'
import { $liveWorkRoster, $liveWorkRosterRoutes } from './live-work-roster'
import * as sessionStore from './session'
import { $sessionStates } from './session-states'
import { $sessionSubagentSummaryById } from './session-subagent-summary'
import { $subagentsBySession, upsertSubagent } from './subagents'
import { $todoProgressBySession, $todosBySession } from './todos'

describe('F3: $sessionStates streaming token updates do not recompute binding-only computeds', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    $sessionStates.set({})
    $backgroundStatusBySession.set({})
    $subagentsBySession.set({})
    $todosBySession.set({})
    $liveWorkRoster.set({})
    $liveWorkRosterRoutes.set({})
  })

  it('triggers 0 recomputations across 20 streamed tokens when storedSessionId is unchanged, and updates on rebind', () => {
    $sessionStates.set({
      rt1: { busy: true, messages: [], storedSessionId: 'stored-1' } as never
    })
    $backgroundStatusBySession.set({
      rt1: [{ id: 'bg-1', state: 'running', title: 'dev', type: 'background' }]
    })
    upsertSubagent('rt1', { goal: 'Audit', status: 'running', subagent_id: 'sub-1' })
    $todosBySession.set({
      rt1: [{ content: 'Step 1', id: 't1', status: 'in_progress' }]
    })

    // Keep all three computeds active as real subscribers do.
    const stops = [
      $backgroundRunningSessionIds.listen(() => {}),
      $sessionSubagentSummaryById.listen(() => {}),
      $todoProgressBySession.listen(() => {})
    ]

    try {
      expect($backgroundRunningSessionIds.get()).toContain('stored-1')
      expect($sessionSubagentSummaryById.get()['stored-1']?.activeCount).toBe(1)
      expect($todoProgressBySession.get()['stored-1']).toBe('0/1')

      const lineageSpy = vi.spyOn(sessionStore, 'lineageAliases')

      // Simulate 20 streamed message-delta publishes with unchanged storedSessionId.
      for (let token = 1; token <= 20; token += 1) {
        const prev = $sessionStates.get()
        $sessionStates.set({
          ...prev,
          rt1: { ...prev.rt1!, messages: [{ content: `tok-${token}` }] as never }
        })
      }

      // 0 recomputations per token (was 3 per token = 60 calls).
      expect(lineageSpy).toHaveBeenCalledTimes(0)

      // Changing storedSessionId still propagates to all three computeds.
      const prev = $sessionStates.get()
      $sessionStates.set({
        ...prev,
        rt1: { ...prev.rt1!, storedSessionId: 'stored-2' }
      })

      expect($backgroundRunningSessionIds.get()).toContain('stored-2')
      expect($sessionSubagentSummaryById.get()['stored-2']?.activeCount).toBe(1)
      expect($todoProgressBySession.get()['stored-2']).toBe('0/1')
    } finally {
      for (const stop of stops) {
        stop()
      }
    }
  })
})
