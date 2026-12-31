/**
 * Browser gestures that land on the app's own chrome — ⌘R with the address bar
 * focused, a mouse's back/forward buttons over the pane's frame.
 *
 * The interesting case is handled elsewhere: when the user is INSIDE the guest
 * page, main acts on the focused webContents directly (see
 * `commandFocusedGuest`), because a webview guest is out-of-process and nothing
 * in this renderer can see it. This registry only covers the other half — focus
 * sitting in Hermes' own DOM, where `activeElement` is authoritative.
 */

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { noteAgentTouch } from '@/lib/preview-touch'
import type { PreviewOwner } from '@/store/preview-ownership'

import { activePreviewTabFor } from './preview-active-tab'

/** Marks a live browser pane so a gesture can find the one holding focus. */
export const PREVIEW_BROWSER_ATTR = 'data-preview-browser'

export interface PreviewNavHandle {
  back: () => void
  forward: () => void
  /** Skips the cache. */
  reload: () => void
  /** The user's Cmd/Ctrl+R: may use what is still fresh. */
  reloadCached?: () => void
}

const handles = new Map<string, PreviewNavHandle>()

/** Register a live browser pane's commands; returns an idempotent remove. */
export function registerPreviewNav(tabId: string, handle: PreviewNavHandle): () => void {
  handles.set(tabId, handle)

  return () => {
    if (handles.get(tabId) === handle) {
      handles.delete(tabId)
    }
  }
}

/** The ACTIVE preview tab's commands among those `owner` (the requesting
 *  session's stored id; omitted = the focused session) may see, for callers
 *  with no focus to key off — the agent's drive_preview, which runs while
 *  focus is in the composer. */
export function activePreviewNav(owner?: PreviewOwner): PreviewNavHandle | null {
  const tab = activePreviewTabFor(owner)

  // Only the agent asks for a page this way; the user's gestures name the focused one.
  if (tab) {
    noteAgentTouch(tab.id)
  }

  return (tab && handles.get(tab.id)) || null
}

/** Run `command` on the browser pane holding DOM focus. False = focus is
 *  elsewhere in the app, so the caller falls back to the app-level meaning. */
export function commandFocusedPreview(command: 'back' | 'forward' | 'hard-reload' | 'reload'): boolean {
  const host = document.activeElement?.closest(`[${PREVIEW_BROWSER_ATTR}]`)

  const nav =
    host && !isElementInHiddenPane(host) ? handles.get(host.getAttribute(PREVIEW_BROWSER_ATTR) || '') : undefined

  if (command === 'reload' || command === 'hard-reload') {
    ;((command === 'reload' && nav?.reloadCached) || nav?.reload)?.()
  } else {
    nav?.[command]()
  }

  return Boolean(nav)
}
