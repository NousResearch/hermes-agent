// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { claimActiveComposer, markActiveComposer, onComposerFocusRequest } from '../chat/composer/focus'

vi.mock('../open-session', () => ({ openSession: vi.fn() }))
vi.mock('@/store/composer', () => ({ reloadPersistedDrafts: vi.fn(), requestComposerDraftSync: vi.fn() }))
vi.mock('@/store/session-states', () => ({ focusOpenSession: () => 'main', sessionTileDelegate: () => null }))

import { useHudHandoff } from './handoff'

type HudChanged = (state: { open: boolean; sessionId: null | string }) => void

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

afterEach(() => {
  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

// A group room beside the chat holds the active-composer key (the user clicked it last). The HUD
// hands its session back to the chat, so the caret must go to that chat, not into the room.
it('puts the caret in the chat the HUD hands back to, not in a room holding the active composer', async () => {
  let emitHudChanged: HudChanged | null = null
  desktopWindow.hermesDesktop = {
    hud: {
      onChanged: (listener: HudChanged) => {
        emitHudChanged = listener

        return () => undefined
      }
    }
  } as unknown as Window['hermesDesktop']

  const room = window.document.createElement('section')
  window.document.body.append(room)
  markActiveComposer('main')
  const release = claimActiveComposer('group-room:r1', room, feature => feature === 'focus')
  const focused: string[] = []
  const off = onComposerFocusRequest(detail => focused.push(detail.target))

  try {
    renderHook(() => useHudHandoff({ navigate: vi.fn(), resumeSession: vi.fn() }))
    emitHudChanged!({ open: true, sessionId: null })
    emitHudChanged!({ open: false, sessionId: null })
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(focused).toEqual(['main'])
  } finally {
    off()
    release()
    room.remove()
  }
})
