// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setPetInfo, setPetRoamMode } from '@/store/pet'
import { appendPetChat, resetPetChat } from '@/store/pet-chat'
import {
  $petChatOpen,
  $petOverlayActive,
  $petOverlayVisible,
  initPetOverlayBridge,
  popInPet,
  popOutPet,
  restorePetOverlay,
  setPetChatOpen,
  setPetOverlayPetAskHandler
} from '@/store/pet-overlay'
import { $petPluginMessage, resetPetPluginMessages } from '@/store/pet-plugin-messages'
import { $selectedStoredSessionId } from '@/store/session'

const PET = { displayName: 'Boba', enabled: true, frameH: 208, frameW: 192, scale: 0.33, spritesheetBase64: 'stub' }

type Control = { type: string; text?: string }

function installApi() {
  const pushes: Array<Record<string, unknown>> = []
  let onControl: ((payload: Control) => void) | null = null
  const api = {
    close: vi.fn(),
    control: vi.fn(),
    onControl: (cb: (payload: Control) => void) => {
      onControl = cb

      return () => {
        onControl = null
      }
    },
    open: vi.fn(async (): Promise<{ bounds: null; ok?: boolean; warm?: boolean }> => ({ bounds: null })),
    pushState: vi.fn((payload: Record<string, unknown>) => {
      pushes.push(payload)
    })
  }

  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { petOverlay: api }

  return { api, fire: (payload: Control) => onControl?.(payload), pushes }
}

describe('pet overlay companion controls', () => {
  let env: ReturnType<typeof installApi>
  let disposeBridge: (() => void) | null = null

  beforeEach(() => {
    env = installApi()
    localStorage.clear()
    resetPetChat()
    resetPetPluginMessages()
    setPetInfo(PET)
    setPetChatOpen(false)
    disposeBridge = initPetOverlayBridge()
  })

  afterEach(() => {
    disposeBridge?.()
    disposeBridge = null
    popInPet()
    setPetChatOpen(false)
    setPetInfo({ enabled: false })
    $selectedStoredSessionId.set(null)
    localStorage.clear()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    vi.restoreAllMocks()
  })

  it('routes pet-ask to the registered handler', () => {
    const seen: string[] = []
    setPetOverlayPetAskHandler(text => {
      seen.push(text)
    })

    env.fire({ type: 'pet-ask', text: 'what happened?' })

    expect(seen).toEqual(['what happened?'])
    setPetOverlayPetAskHandler(null)
  })

  it('toggles the panel on chat-open', () => {
    env.fire({ type: 'chat-open' })
    expect($petChatOpen.get()).toBe(true)

    env.fire({ type: 'chat-open' })
    expect($petChatOpen.get()).toBe(false)
  })

  it('minimize hides the panel and leaves no rest cue (D1: pet stays active)', () => {
    setPetChatOpen(true)

    env.fire({ type: 'chat-minimize' })

    expect($petChatOpen.get()).toBe(false)
    expect($petPluginMessage.get()).toBeNull()
  })

  it('close hides the panel and leaves a resting cue in the bubble (D1)', () => {
    setPetChatOpen(true)

    env.fire({ type: 'chat-close' })

    expect($petChatOpen.get()).toBe(false)
    expect($petPluginMessage.get()?.text).toContain('resting')
  })

  it('pushes chat state to the overlay: open flag, focused session, its thread', async () => {
    popOutPet({ x: 100, y: 100, width: 64, height: 64 })
    await vi.waitFor(() => expect(env.pushes.length).toBeGreaterThan(0))

    $selectedStoredSessionId.set('s1')
    appendPetChat('s1', { role: 'user', text: 'what happened?' })
    setPetChatOpen(true)

    await vi.waitFor(() => {
      const last = env.pushes.at(-1)
      expect(last?.chatOpen).toBe(true)
      expect(last?.chatSessionId).toBe('s1')
      expect(last?.chatMessages).toEqual([expect.objectContaining({ text: 'what happened?' })])
    })
  })

  it('restorePetOverlay stays locked inside Hermes unless Desktop roaming is selected', () => {
    localStorage.setItem('hermes.desktop.pet-overlay-bounds.v1', JSON.stringify({ x: 100, y: 100, width: 80, height: 85 }))

    setPetRoamMode('window')
    $petOverlayActive.set(true)
    restorePetOverlay()
    expect(env.api.open).not.toHaveBeenCalled()
    expect($petOverlayActive.get()).toBe(false)

    setPetRoamMode('off')
    $petOverlayActive.set(true)
    restorePetOverlay()
    expect(env.api.open).not.toHaveBeenCalled()
    expect($petOverlayActive.get()).toBe(false)

    setPetRoamMode('desktop')
    $petOverlayActive.set(true)
    restorePetOverlay()
    expect(env.api.open).toHaveBeenCalledTimes(1)
  })

  it('keeps the in-window pet visible until a cold overlay sends ready, and hands off immediately for a warm overlay', async () => {
    // Cold open (warm: false) — stays visible in-window until overlay signals ready.
    env.api.open.mockResolvedValueOnce({ bounds: null, ok: true, warm: false })
    popOutPet({ x: 100, y: 100, width: 64, height: 64 })
    await vi.waitFor(() => expect(env.api.open).toHaveBeenCalledTimes(1))
    expect($petOverlayActive.get()).toBe(true)
    expect($petOverlayVisible.get()).toBe(false)

    env.fire({ type: 'ready' })
    expect($petOverlayVisible.get()).toBe(true)

    // Popping back in flips visible off immediately and pauses the warm overlay.
    popInPet()
    expect($petOverlayVisible.get()).toBe(false)
    expect($petOverlayActive.get()).toBe(false)
    expect(env.pushes.at(-1)?.roamMode).toBe('off')

    // Warm reopen (warm: true) — hands off immediately without waiting for cold mount.
    env.api.open.mockResolvedValueOnce({ bounds: null, ok: true, warm: true })
    popOutPet({ x: 120, y: 120, width: 64, height: 64 })
    await vi.waitFor(() => expect($petOverlayVisible.get()).toBe(true))
  })
})