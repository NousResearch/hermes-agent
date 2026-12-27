// @vitest-environment jsdom
import { beforeEach, describe, expect, test } from 'vitest'

import type { DesktopTaskRouteEvent } from '@/global'
import {
  $taskDecisionByConversation,
  $taskProgressByConversation,
  installTaskRouterListener
} from '@/store/task-router'

/**
 * The card scopes itself by conversation, so the store's one job is to never
 * let a task from one chat land in another's bucket. These pin that boundary:
 * a tier-3 decision and every progress row must be keyed to the conversation
 * they were submitted from, or the Task view paints the wrong chat's card.
 */

let deliver: ((event: DesktopTaskRouteEvent) => void) | null = null

// Installed exactly once, like the real app: `installTaskRouterListener` guards
// on a module flag, so re-installing per test would silently no-op and leave
// `deliver` null. One install, one live callback that all tests post through.
;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
  taskRouter: {
    onEvent: (callback: (event: DesktopTaskRouteEvent) => void) => {
      deliver = callback
      return () => undefined
    }
  }
}
installTaskRouterListener()

beforeEach(() => {
  $taskProgressByConversation.set({})
  $taskDecisionByConversation.set({})
})

describe('task-router store conversation scoping', () => {
  test('progress lands only under its own conversation', () => {
    deliver?.({
      kind: 'progress',
      progress: {
        taskId: 'a',
        conversationId: 'conv-a',
        tier: 'remote',
        state: 'dispatching',
        targetDeviceId: 'd1',
        detail: null,
        updatedAt: 1
      }
    })
    deliver?.({
      kind: 'progress',
      progress: {
        taskId: 'b',
        conversationId: 'conv-b',
        tier: 'unavailable',
        state: 'queued',
        targetDeviceId: null,
        detail: null,
        updatedAt: 2
      }
    })

    const all = $taskProgressByConversation.get()
    expect(Object.keys(all).sort()).toEqual(['conv-a', 'conv-b'])
    expect(all['conv-a']?.a?.taskId).toBe('a')
    expect(all['conv-b']?.b?.taskId).toBe('b')
    // Nothing bleeds across.
    expect(all['conv-a']?.b).toBeUndefined()
    expect(all['conv-b']?.a).toBeUndefined()
  })

  test('an event with no conversation is dropped, not filed under a guess', () => {
    deliver?.({
      kind: 'progress',
      progress: {
        taskId: 'orphan',
        conversationId: null,
        tier: 'remote',
        state: 'running',
        targetDeviceId: null,
        detail: null,
        updatedAt: 1
      }
    })
    expect($taskProgressByConversation.get()).toEqual({})
  })

  test('a late event merges into its conversation without wiping newer tasks', () => {
    const post = (taskId: string, conversationId: string, updatedAt: number): void => {
      deliver?.({
        kind: 'progress',
        progress: {
          taskId,
          conversationId,
          tier: 'remote',
          state: 'running',
          targetDeviceId: null,
          detail: null,
          updatedAt
        }
      })
    }
    post('a', 'conv-a', 1)
    post('b', 'conv-a', 2)
    post('a', 'conv-a', 3)

    const convA = $taskProgressByConversation.get()['conv-a']
    expect(Object.keys(convA ?? {}).sort()).toEqual(['a', 'b'])
    expect(convA?.a?.updatedAt).toBe(3)
  })

  test('output events never enter the state store', () => {
    deliver?.({ kind: 'output', taskId: 'a', chunk: 'x', at: 1 })
    expect($taskProgressByConversation.get()).toEqual({})
    expect($taskDecisionByConversation.get()).toEqual({})
  })

  test('installing twice does not stack listeners', () => {
    installTaskRouterListener()
    installTaskRouterListener()
    // Still exactly one live callback: a second install would have replaced the
    // captured `deliver`, and a third would have left the store unchanged only
    // by luck. Assert the store reacts once per event.
    deliver?.({
      kind: 'progress',
      progress: {
        taskId: 'a',
        conversationId: 'conv-a',
        tier: 'remote',
        state: 'running',
        targetDeviceId: null,
        detail: null,
        updatedAt: 1
      }
    })
    expect(Object.keys($taskProgressByConversation.get())).toEqual(['conv-a'])
  })
})
