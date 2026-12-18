// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const openHud = vi.fn()

vi.mock('@/store/hud', () => ({ openHud: (...args: unknown[]) => openHud(...args) }))

import { $petInfo } from '@/store/pet'
import { $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { performPetClick } from './pet-overlay'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

const focusApp = vi.fn()

function session(id: string): SessionInfo {
  return { created_at: '', id, title: id, updated_at: '' } as unknown as SessionInfo
}

beforeEach(() => {
  openHud.mockClear()
  focusApp.mockClear()
  desktopWindow.hermesDesktop = { petOverlay: { focusApp } } as unknown as Window['hermesDesktop']
  $petInfo.set({ enabled: true, clickAction: 'app' })
  $sessions.set([])
})

afterEach(() => {
  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

describe('pet click action', () => {
  it('raises the app window by default', () => {
    performPetClick()

    expect(focusApp).toHaveBeenCalledTimes(1)
    expect(openHud).not.toHaveBeenCalled()
  })

  it('opens the mini HUD on the most recent session with the session list showing', () => {
    $petInfo.set({ enabled: true, clickAction: 'hud' })
    $sessions.set([session('newest'), session('older')])

    performPetClick()

    expect(openHud).toHaveBeenCalledWith('newest', { pick: true })
    expect(focusApp).not.toHaveBeenCalled()
  })

  it('still opens the HUD when no recent session is cached', () => {
    $petInfo.set({ enabled: true, clickAction: 'hud' })

    performPetClick()

    expect(openHud).toHaveBeenCalledWith(null, { pick: true })
  })
})
