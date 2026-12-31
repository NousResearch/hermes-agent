/**
 * What a right-click landed on, resolved from the DOM.
 *
 * One resolver so every surface agrees on ownership. Order encodes priority:
 * an editable wins over the link wrapping it (the caret is where the user is
 * working), a link wins over the image inside it for the LINK section — the
 * image section still appears because the target carries both.
 */

import { previewSelectAllText } from '@/app/chat/right-rail/preview-select-all'
import { linkSource } from '@/lib/external-link'
import { replyExcerpt, type ReplyTarget } from '@/store/reply-target'

import { captureComposerMenuTarget, type ComposerMenuTarget } from './composer-menu'

export interface ContextMenuDomTarget {
  /** Set only when the click landed in a composer: what the composer
   *  context-menu area may see and act on (see `composer-menu.ts`). */
  composer: ComposerMenuTarget | null
  /** The enclosing dialog content node, when the click landed inside one. */
  dialogPortalContainer: HTMLElement | null
  /** The clicked editable, when the click landed in one. */
  editable: HTMLElement | null
  /** Selection or insertion point inside a contenteditable before the menu takes focus. */
  editableRange: Range | null
  /** `href` of the enclosing anchor, as written (never absolutized). */
  linkUrl: string
  /** The chat the link or image belongs to, when that is not the one in front. */
  linkChat?: string
  /** Source URL of the clicked image, when the click landed on one. */
  imageUrl: string
  /** True when the click landed on an `<img>` (imageUrl may still be empty
   *  for a broken image; Copy image works through coordinates either way). */
  onImage: boolean
  /** The live selection's text at the moment of the click. */
  selectionText: string
  /** The message this right-click landed in, when that message offers Reply. */
  reply?: ReplyMenuTarget
}

export interface ReplyMenuTarget {
  composerTarget?: string
  reply: ReplyTarget
  sessionKey: string
}

/** Form fields and `contenteditable` hosts. Mirrors the keybind helper, but
 *  returns the element so the menu can act on it. */
function editableFrom(element: Element | null): HTMLElement | null {
  if (!element) {
    return null
  }

  if (element instanceof HTMLInputElement || element instanceof HTMLTextAreaElement) {
    return element.disabled || element.readOnly ? null : element
  }

  const host = element.closest('[contenteditable]')

  return host instanceof HTMLElement && host.isContentEditable ? host : null
}

/** The enclosing message (its root carries the durable ids and chat key). */
function replyMenuTarget(element: Element | null, selectionText: string): ReplyMenuTarget | undefined {
  const root = element?.closest<HTMLElement>('[data-reply-message-id]')
  const sessionKey = root?.dataset.replySessionKey
  const messageId = root?.dataset.replyMessageId ?? root?.dataset.messageId
  const author = root?.dataset.replyRole === 'assistant' ? 'assistant' : 'user'

  if (!root || !sessionKey || !messageId) {
    return undefined
  }

  const selection =
    selectionText && window.getSelection()
      ? Array.from({ length: window.getSelection()?.rangeCount ?? 0 }, (_, index) =>
          window.getSelection()?.getRangeAt(index)
        ).some(range => range && root.contains(range.commonAncestorContainer))
      : false
  // Assistant prose arrives as one marked part per text segment; tool drawers, reasoning
  // accordions and stopped/error notices live in the same message but carry no marker, so they
  // are never scraped into the quote. Multiple segments join in transcript order.
  const content = Array.from(root.querySelectorAll('[data-reply-content]'), node => node.textContent?.trim() ?? '')
    .filter(Boolean)
    .join('\n')
  const excerpt = replyExcerpt(selection ? selectionText : content)

  if (!excerpt) {
    return undefined
  }

  const rowValue = root.dataset.replyRowId
  const rowId = rowValue && /^\d+$/.test(rowValue) ? Number(rowValue) : undefined

  return {
    composerTarget: root.closest<HTMLElement>('[data-composer-target]')?.dataset.composerTarget,
    reply: { author, excerpt, messageId, ...(rowId !== undefined ? { rowId } : {}) },
    sessionKey
  }
}

export function resolveDomTarget(element: Element | null): ContextMenuDomTarget {
  const anchor = element?.closest('a[href]')
  const dialogContent = element?.closest('[data-slot="dialog-content"]')
  const image = element?.closest('img')
  const linkUrl = anchor?.getAttribute('href')?.trim() ?? ''
  const editable = editableFrom(element)
  const selection = window.getSelection()
  const selectionText = selection?.toString().trim() ?? ''
  const range = editable?.isContentEditable && selection?.rangeCount ? selection.getRangeAt(0) : null
  const editableRange = range && editable?.contains(range.commonAncestorContainer) ? range.cloneRange() : null

  return {
    composer: captureComposerMenuTarget(editable, editableRange),
    dialogPortalContainer: dialogContent instanceof HTMLElement ? dialogContent : null,
    editable,
    editableRange,
    // A placeholder anchor is not a link the menu can act on.
    linkUrl: linkUrl === '#' ? '' : linkUrl,
    linkChat: linkSource(element),
    imageUrl: image instanceof HTMLImageElement ? image.currentSrc || image.src : '',
    onImage: Boolean(image),
    // An intact select-all of a windowed file preview copies its whole buffer,
    // not the rendered rows the DOM selection holds.
    selectionText: previewSelectAllText() ?? selectionText,
    reply: replyMenuTarget(element, selectionText)
  }
}

/** True when `url` is something the in-app browser can render. */
export function isWebUrl(url: string): boolean {
  return /^https?:\/\//i.test(url)
}
