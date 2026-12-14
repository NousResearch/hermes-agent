import { Codecs, persistentAtom } from '@/lib/persisted'

/** The session status & materials pane's id in the layout tree. */
export const SESSION_STATUS_PANE_ID = 'session-status'

/** Whether the status & materials pane is open. A plain remembered preference: `modeBound` only
 *  accepts the keys of interface-mode's policy table, and this pane has no per-mode resting state. */
export const $sessionStatusOpen = persistentAtom('hermes.desktop.sessionStatusOpen', false, Codecs.bool)

export const openSessionStatus = () => $sessionStatusOpen.set(true)

export const closeSessionStatus = () => $sessionStatusOpen.set(false)

export const toggleSessionStatus = () => $sessionStatusOpen.set(!$sessionStatusOpen.get())
