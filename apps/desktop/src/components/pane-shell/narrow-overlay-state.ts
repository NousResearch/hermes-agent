import { atom, computed } from 'nanostores'

/** Transient visible overlay pane ids (including aliases and zone mates).
 * Docked/persisted open flags do not describe the narrow overlay. Ordered:
 * the revealed pane's ids first, its zone mates after, so `[...set][0]` names
 * the sheet on screen. Being in the set only means having a tab there. */
export const $narrowOverlayPaneIds = atom<ReadonlySet<string>>(new Set())

/** The one pane the narrow overlay is showing, or null while it is closed. */
export const $shownOverlayPane = computed($narrowOverlayPaneIds, ids => [...ids][0] ?? null)
