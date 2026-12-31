import { atom, computed, type ReadableAtom } from 'nanostores'

import type { PreviewCapture } from '../../electron/preview-guest-permissions'

import { $previewTabs, previewTabInAnyProfile } from './preview'
import {
  $draftMachine,
  $pendingRuntimeByTab,
  $rotatedSessionIds,
  currentSessionId,
  sessionConnectionId
} from './preview-ownership'
import {
  $connection,
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from './session'

export type CaptureUse = 'both' | PreviewCapture

export interface PageCapture {
  site: string
  stop: () => void
  tabId: string
  use: CaptureUse
}

/** Pages with the camera or microphone, in the order they got it. Memory-only, one window's own. */
const $captures = atom<readonly PageCapture[]>([])

/** Those of them whose own Stop button the user cannot see: another chat, Settings, a closed column. */
export const $unseenCaptures = atom<readonly PageCapture[]>([])

const without = (list: readonly PageCapture[], tabId: string) => list.filter(item => item.tabId !== tabId)

/** `tabId`'s page was given the camera or microphone; returns the end of it. */
export function notePageCapture(capture: PageCapture): () => void {
  $captures.set([...without($captures.get(), capture.tabId), capture])

  return () => {
    $captures.set($captures.get().filter(item => item !== capture))
    $unseenCaptures.set($unseenCaptures.get().filter(item => item !== capture))
  }
}

export function setPageCaptureSeen(capture: PageCapture, seen: boolean): void {
  const others = without($unseenCaptures.get(), capture.tabId)

  $unseenCaptures.set(seen ? others : [...others, capture])
}

/** The machine this window is on; a remote one from before the connection list has only its address. */
function windowMachine(): string | undefined {
  const connection = $connection.get()

  if (!connection) {
    return undefined
  }

  return connection.connectionId?.trim() || (connection.mode === 'remote' ? `remote ${connection.baseUrl}` : 'local')
}

/** A chat's machine by its own row or owner note. A row that names none is this window's, unless the
 *  window is on a listed remote: local rows are written without a name too, and that would be a guess. */
function savedChatMachine(sessionId: string): string | undefined {
  const row = ownerLookupSessionRows().find(item => sessionMatchesStoredId(item, sessionId))
  const named = row?.connection_id?.trim() || sessionConnectionId(sessionId)
  const connectionId = $connection.get()?.connectionId?.trim()

  return named || (row && (!connectionId || connectionId === 'local') ? windowMachine() : undefined)
}

/** The machine of the agent that owns `tabId`; undefined while nothing says so for certain. A tab's own
 *  stamp counts only until it has a chat: older versions stamped the window's machine (`onOtherMachine`). */
export function previewTabMachine(tabId: string): string | undefined {
  const tab = previewTabInAnyProfile(tabId)
  const sessionId = currentSessionId(tab?.sessionId)

  if (!tab || sessionId) {
    return sessionId ? savedChatMachine(sessionId) : undefined
  }

  // A page of a chat that is still being created, maybe on another machine, is not the draft's on screen.
  const draft = $pendingRuntimeByTab.get().has(tabId) ? undefined : ($draftMachine.get() ?? windowMachine())

  return tab.connectionId?.trim() || draft || undefined
}

/** `previewTabMachine`, followed: after a restart the tab is there before the list its chat is in. */
export const previewTabMachineStore = (tabId: string): ReadableAtom<string | undefined> =>
  computed(
    [
      $previewTabs,
      $sessions,
      $cronSessions,
      $messagingSessions,
      $unlistedSessionOwnerRows,
      $sessionOwnerHintsVersion,
      $rotatedSessionIds,
      $pendingRuntimeByTab,
      $draftMachine,
      $connection
    ],
    () => previewTabMachine(tabId)
  )

/** The page is in a call: letting it go to save memory would hang up. */
export const pageCaptures = (tabId: string): boolean => $captures.get().some(item => item.tabId === tabId)
