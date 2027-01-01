// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setRememberedSessionId } from './session'

describe('launch-restore initial state', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('starts settled when saved resume_last_session is false for the local profile', async () => {
    vi.stubGlobal('hermesDesktop', { localProfile: 'default' })
    setRememberedSessionId('sess-1', 'default')
    window.localStorage.setItem('hermes-desktop-resume-last-session-v1:default', '0')

    const { $launchRestore } = await import('./launch-restore')
    expect($launchRestore.get()).toBe('settled')
  })

  it('starts pending when a remembered chat exists and resume_last_session is not saved as false', async () => {
    vi.stubGlobal('hermesDesktop', { localProfile: 'default' })
    setRememberedSessionId('sess-1', 'default')

    const { $launchRestore } = await import('./launch-restore')
    expect($launchRestore.get()).toBe('pending')
  })
})
