import { atom } from 'nanostores'

import type { DesktopConnectionKind } from '@/global'

import { $portalShell } from './shell-variant'

export interface NewSessionAgent {
  connectionId: null | string
  connectionKind?: DesktopConnectionKind
  /** The machine's name. */
  gateway: string
  label: string
  profile: string
  targetProfile?: string
}

/** The agent New chat (button and shortcut) starts now, as the mounted New-chat row resolved it, unless a
 *  group chat in front names one (`$frontWorkspaceAgent`, which goes first);
 *  null with no row on screen or no agent listed, when the shortcut takes the plain fresh draft. */
export const $newSessionAgent = atom<NewSessionAgent | null>(null)

/** Opens a chat with this window's own fresh draft, or with the agent the redesigned New-chat row
 *  targets; answers whether it opened one. */
type NewSessionCommand = () => boolean

let claimant: NewSessionCommand | null = null

/** The mounted redesigned sidebar's New-chat row claims the New session command while it is on
 *  screen; returns the release. The command answers whether it opened a chat, so a row that has
 *  nothing to start hands the chord back instead of eating it. */
export function claimSimplifiedNewSession(command: NewSessionCommand): () => void {
  claimant = command

  return () => {
    if (claimant === command) {
      claimant = null
    }
  }
}

/** Runs the claimed command when the portal shell has one mounted; a `false` answer — no portal
 *  shell, no sidebar row mounted, or a row that could not open a chat — keeps the caller's own
 *  fresh-draft path, so the shortcut never dies on a sidebar it cannot reach. */
export function requestSimplifiedNewSession(): boolean {
  if (!$portalShell.get() || !claimant) {
    return false
  }

  return claimant()
}
