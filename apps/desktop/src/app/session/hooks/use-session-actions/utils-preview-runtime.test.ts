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

describe('applyStoredSessionPreviewRuntimeInfo transient effort/tier/fast reset', () => {
  it('clears visible effort/service-tier/fast without writing or removing localStorage keys', () => {
    setCurrentReasoningEffort('high')
    setCurrentServiceTier('priority')
    setCurrentFastMode(true)
    const setSpy = vi.spyOn(window.localStorage, 'setItem')
    const removeSpy = vi.spyOn(window.localStorage, 'removeItem')

    try {
      applyStoredSessionPreviewRuntimeInfo({ cwd: '', model: 'claude-opus-5-5' }, 'session-next')

      expect($currentReasoningEffort.get()).toBe('')
      expect($currentServiceTier.get()).toBe('')
      expect($currentFastMode.get()).toBe(false)
      expect(localStorage.getItem('hermes.desktop.composer.reasoning-effort')).toBe('high')
      expect(localStorage.getItem('hermes.desktop.composer.service-tier')).toBe('priority')
      expect(localStorage.getItem('hermes.desktop.composer.fast')).toBe('true')
      expect(setSpy).not.toHaveBeenCalled()
      expect(removeSpy).not.toHaveBeenCalled()
    } finally {
      setSpy.mockRestore()
      removeSpy.mockRestore()
    }
  })
})
