import { atom } from 'nanostores'

import type { ParkedEditor } from '@/components/chat/code-editor-parking'

// Unsaved spot-editor drafts, keyed by tab id: a file's url can be respelled or
// renamed under an open tab, and two chats can edit the same file. The editor in
// `preview-file.tsx` is the sole writer. A file preview's body unmounts
// whenever its session leaves the screen (only live pages are retained) or
// the zone evicts an inactive tab, so the draft cannot live in the component:
// here it survives the unmount, a remount restores it, and closing its tab can
// see it and ask first (inspired by Claude Cowork's Files pane, which prompts
// before leaving a session with unsaved edits). Memory-only.
export interface PreviewDraft {
  /** The disk text the edit started from (the save-time conflict check). */
  baseline: string
  draft: string
  /** The editor that held `draft`, once it unmounted: undo history, caret and scroll. The next edit drops it. */
  editor?: null | ParkedEditor
  /** The connection/profile the edit belongs to; saving elsewhere is refused. */
  scope: string
}

const drafts = new Map<string, PreviewDraft>()

// Ids of the tabs holding a draft, for reactive readers (tab chrome, close confirmation).
export const $dirtyPreviewUrls = atom<Record<string, true>>({})

export function setPreviewDraft(tabId: string, draft: null | PreviewDraft): void {
  if (!tabId) {
    return
  }

  const had = drafts.has(tabId)

  if (draft) {
    drafts.set(tabId, draft)
  } else {
    drafts.delete(tabId)
  }

  if (had === Boolean(draft)) {
    return
  }

  const next = { ...$dirtyPreviewUrls.get() }

  if (draft) {
    next[tabId] = true
  } else {
    delete next[tabId]
  }

  $dirtyPreviewUrls.set(next)
}

export function previewDraft(tabId: string): PreviewDraft | undefined {
  return drafts.get(tabId)
}

/** Editor props for `text`: what it continues from, and where its state goes when it unmounts. */
export function resumablePreviewEditor(tabId: string, text: string) {
  return {
    initialValue: text,
    onPark: (editor: null | ParkedEditor) => {
      const draft = drafts.get(tabId)

      // Without a draft there is nothing to come back to.
      if (draft) {
        drafts.set(tabId, { ...draft, editor })
      }
    },
    parked: drafts.get(tabId)?.editor
  }
}

/** Tabs (ids) whose close is waiting on the discard confirmation, in the
 *  order they were asked; the dialog answers the first. */
export const $pendingPreviewDiscards = atom<readonly string[]>([])

/** Of the tabs asked to close, queue the ones holding a draft for the discard
 *  confirmation and return the rest, which may close now. */
export function holdDraftedTabs(requested: ReadonlySet<string>): ReadonlySet<string> {
  const held = [...requested].filter(id => drafts.has(id))

  if (held.length > 0) {
    $pendingPreviewDiscards.set([...new Set([...$pendingPreviewDiscards.get(), ...held])])
  }

  return new Set([...requested].filter(id => !drafts.has(id)))
}

export function dequeuePreviewDiscard(tabId: string): void {
  $pendingPreviewDiscards.set($pendingPreviewDiscards.get().filter(id => id !== tabId))
}

/** Forget every draft whose tab is not in `keep` (it closed). */
export function prunePreviewDrafts(keep: ReadonlySet<string>): void {
  for (const tabId of [...drafts.keys()]) {
    if (!keep.has(tabId)) {
      setPreviewDraft(tabId, null)
    }
  }
}

/** A tab with unsaved edits stays on the text editor when its file becomes audio or video: the draft
 *  lives in the editor, and swapping in the player would drop it. */
export function kindKeepingDraft<Kind extends string | undefined>(kind: Kind, dirty: boolean): 'text' | Kind {
  return dirty && (kind === 'audio' || kind === 'video') ? 'text' : kind
}
