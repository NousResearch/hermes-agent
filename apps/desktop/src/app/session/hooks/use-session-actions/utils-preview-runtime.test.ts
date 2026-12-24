// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import {
  $currentFastMode,
  $currentReasoningEffort,
  $currentServiceTier,
  setCurrentFastMode,
  setCurrentReasoningEffort,
  setCurrentServiceTier
} from '@/store/session'

import { applyStoredSessionPreviewRuntimeInfo } from './utils'

describe('applyStoredSessionPreviewRuntimeInfo persisted effort/tier/fast reset', () => {
  it('clears persisted effort/service-tier/fast on cold resume preview so a restart does not inherit the previous chat, and skips repeat writes once cleared', () => {
    setCurrentReasoningEffort('high')
    setCurrentServiceTier('priority')
    setCurrentFastMode(true)

    applyStoredSessionPreviewRuntimeInfo({ cwd: '', model: 'claude-opus-5-5' }, 'session-next')

    expect($currentReasoningEffort.get()).toBe('')
    expect($currentServiceTier.get()).toBe('')
    expect($currentFastMode.get()).toBe(false)
    expect(window.localStorage.getItem('hermes.desktop.composer.reasoning-effort')).toBeNull()
    expect(window.localStorage.getItem('hermes.desktop.composer.service-tier')).toBe('')
    expect(window.localStorage.getItem('hermes.desktop.composer.fast')).toBe('false')

    const setSpy = vi.spyOn(window.localStorage, 'setItem')
    const removeSpy = vi.spyOn(window.localStorage, 'removeItem')

    try {
      applyStoredSessionPreviewRuntimeInfo({ cwd: '', model: 'claude-opus-5-5' }, 'session-third')

      expect(setSpy).not.toHaveBeenCalled()
      expect(removeSpy).not.toHaveBeenCalled()
    } finally {
      setSpy.mockRestore()
      removeSpy.mockRestore()
    }
  })
})
