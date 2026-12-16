/**
 * Paste-to-focus: the paste twin of type-to-focus. A ⌘V/Ctrl+V landing on
 * non-editable chrome (the transcript, empty chat, the window body) routes the
 * clipboard into the active composer instead of dying on the body — images
 * attach, text inserts (links/paths chipping exactly like a focused paste),
 * and the composer takes focus so the user keeps typing.
 *
 * Clipboard data is only readable synchronously inside the paste event, so the
 * window listener extracts everything here and the payload rides the composer
 * bus. Editable targets keep their own paste handlers, and the same surfaces
 * that block type-to-focus (dialogs, menus, terminal, full pages) block this.
 */

import { sanitizeComposerInput } from '@/lib/composer-input-sanitize'
import { DATA_IMAGE_URL_RE } from '@/lib/embedded-images'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { composerFocusBlockedBySurface } from '@/lib/keybinds/composer-focus-keys'

import {
  type ComposerTarget,
  getActiveComposer,
  requestComposerAttachImages,
  requestComposerAttachPastedText,
  requestComposerFocus,
  requestComposerInsert
} from './focus'
import { shouldConvertPasteToAttachment } from './large-paste'
import { pathifyRefs } from './path-refs'
import { extractClipboardImageBlobs } from './text-utils'
import { linkifyUrls } from './url-refs'

/** Inline insertion for text that reached here (short pastes, and the fallback
 *  when a large paste could not be attached). Links land as `@url:` chips and
 *  bare `@path` tokens promote, exactly like a focused paste. */
function insertInline(text: string, target: ComposerTarget) {
  requestComposerInsert(pathifyRefs(linkifyUrls(text)), { mode: 'inline', target })
}

/** Route clipboard contents to the active composer. True when it carried
 *  something a composer can take (the caller should swallow the event). */
export function routeClipboardToComposer(clipboard: DataTransfer): boolean {
  const blobs = extractClipboardImageBlobs(clipboard)
  const text = sanitizeComposerInput(clipboard.getData('text').trim())

  if (blobs.length > 0) {
    requestComposerAttachImages(blobs)
  }

  // A bare `data:` URL IS the image attached above — not text to insert.
  if (text && !DATA_IMAGE_URL_RE.test(text)) {
    const target = getActiveComposer('insert')

    // One policy with ChatBar's focused `handlePaste`: past the large-paste
    // threshold the payload becomes a `.txt` attachment chip instead of
    // flooding the composer. Falls back to inline insertion when attaching is
    // unsupported or fails (edit composer, group room, messaging chat, no
    // bridge, write failure), matching the focused path.
    if (shouldConvertPasteToAttachment(text)) {
      void requestComposerAttachPastedText(text, { target }).then(handled => {
        if (!handled) {
          insertInline(text, target)
        }
      })
    } else {
      insertInline(text, target)
    }

    return true
  }

  if (blobs.length > 0) {
    // Image-only paste: pull focus so the attach lands somewhere visible.
    requestComposerFocus('active')

    return true
  }

  return false
}

/** The window-level `paste` dispatcher (use-keybinds registers it beside the
 *  keydown listener). Yields to editables — they own their own paste — and to
 *  every surface that owns its keys per type-to-focus. */
export function handleWindowPaste(event: ClipboardEvent) {
  if (
    event.defaultPrevented ||
    !event.clipboardData ||
    isEditableTarget(event.target) ||
    composerFocusBlockedBySurface()
  ) {
    return
  }

  if (routeClipboardToComposer(event.clipboardData)) {
    event.preventDefault()
  }
}
