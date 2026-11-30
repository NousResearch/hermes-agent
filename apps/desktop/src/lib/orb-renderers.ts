import { atom } from 'nanostores'

import type { Contribution } from '@/contrib/types'
import { persistString, storedString } from '@/lib/storage'

/**
 * ORB RENDERERS — any orb animation as a contribution area.
 *
 * Wherever the app shows that Hermes is listening, thinking, speaking or
 * running a tool, it draws a small built-in indicator. A plugin registers an
 * orb under `orbs.renderers` and, while one is registered, the app draws it in
 * those spots instead. With none registered nothing changes.
 *
 * The contract is deliberately tiny so an existing orb library plugs in with a
 * few lines: mount into an element, take a state, take an audio level, clean
 * up. `lanesKitOrb` adapts lanes-kit (and through it thinking-orbs, ice-orb and
 * jarvis-orb) with no dependency on it.
 */

export const ORB_RENDERER_AREA = 'orbs.renderers'

export type OrbState = 'idle' | 'listening' | 'speaking' | 'thinking' | 'tool'

export const ORB_STATES: readonly OrbState[] = ['idle', 'listening', 'thinking', 'speaking', 'tool']

/** What the app hands a renderer when it mounts. */
export interface OrbMountInit {
  /** 0..1 microphone / playback level at mount time. */
  level: number
  /** Square edge in CSS px. The renderer fills its element; the app sizes it. */
  size: number
  state: OrbState
}

/** One mounted orb. */
export interface OrbRenderer {
  /** Stop all work and remove what it added to the element. */
  destroy(): void
  /** 0..1, called as often as the audio level changes. Optional. */
  setLevel?(level: number): void
  /** What the app is doing now. Called on every change, never with the same state twice in a row. */
  setState(state: OrbState): void
}

/** Payload of an `orbs.renderers` contribution's `data`. */
export interface OrbRendererContribution {
  /** Name shown where orbs are listed. Defaults to the contribution id. */
  label?: string
  /** Draw into `el` (already sized, empty). Throwing falls back to the built-in indicator. */
  mount(el: HTMLElement, init: OrbMountInit): OrbRenderer
}

/** `'default'` always selects the built-in indicator. */
export const DEFAULT_ORB_ID = 'default'

const STORAGE_KEY = 'hermes.desktop.orb'

/** The orb the user picked (a contribution id), or null for "first registered". Desktop-local. */
export const $activeOrbId = atom<null | string>(storedString(STORAGE_KEY))

export function setActiveOrb(id: null | string) {
  $activeOrbId.set(id)
  persistString(STORAGE_KEY, id)
}

export function isOrbContribution(
  contribution: Contribution
): contribution is Contribution & { data: OrbRendererContribution } {
  const data = contribution.data as Partial<OrbRendererContribution> | undefined

  return contribution.enabled !== false && typeof data?.mount === 'function'
}

/** The registered orb to draw, or null for the built-in indicator. */
export function pickOrb(contributions: readonly Contribution[], activeId: null | string) {
  if (activeId === DEFAULT_ORB_ID) {
    return null
  }

  const orbs = contributions.filter(isOrbContribution)

  return orbs.find(orb => orb.id === activeId) ?? orbs[0] ?? null
}
