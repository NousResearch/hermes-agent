import { atom } from 'nanostores'

import type { PreviewCapture } from '../../electron/preview-guest-permissions'

import { previewTabInAnyProfile } from './preview'
import { chatMachine } from './preview-ownership'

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

/** The machine of the agent that owns `tabId`; its chat decides once there is one (`onOtherMachine`). */
export function previewTabMachine(tabId: string): string {
  const tab = previewTabInAnyProfile(tabId)

  return (tab?.sessionId && chatMachine(tab.sessionId)) || tab?.connectionId?.trim() || 'local'
}

/** The page is in a call: letting it go to save memory would hang up. */
export const pageCaptures = (tabId: string): boolean => $captures.get().some(item => item.tabId === tabId)
