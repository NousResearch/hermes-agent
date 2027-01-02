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

import { captureComposerMenuTarget, type ComposerMenuTarget } from './composer-menu'

export interface ContextMenuDomTarget {
  /** Set only when the click landed in a composer: what the composer
   *  context-menu area may see and act on (see `composer-menu.ts`). */
  composer: ComposerMenuTarget | null
  /** The enclosing dialog content node, when the click landed inside one. */
  dialogPortalContainer: HTMLElement | null
  /** The clicked editable, when the click landed in one. */
  editable: HTMLElement | null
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
  /** The quote this right-click can send to a composer, when there is one. */
  reply?: ReplyMenuTarget
}

export interface ReplyMenuTarget {
  /** Focus-bus key of the chat surface the click landed in. */
  composerTarget: string
  /** The FULL text to quote — the live selection, else the message's prose. */
  text: string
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

/**
 * The quote a right-click can hand to a composer: the live selection when it
 * sits inside a quotable message, else that message's own prose — never
 * truncated. Outside a message, a plain selection in a chat surface still
 * quotes. Nothing is offered without a composer to quote into (a watch window
 * has none) or inside an editable field.
 */
function replyMenuTarget(
  element: Element | null,
  selectionText: string,
  editable: HTMLElement | null
): ReplyMenuTarget | undefined {
  const composerTarget = element?.closest<HTMLElement>('[data-composer-target]')?.dataset.composerTarget

  if (!composerTarget || editable) {
    return undefined
  }

  const root = element?.closest<HTMLElement>('[data-reply-message-id]')

  if (!root) {
    return selectionText ? { composerTarget, text: selectionText } : undefined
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
  const text = (selection ? selectionText : content).trim()

  return text ? { composerTarget, text } : undefined
}

export function resolveDomTarget(element: Element | null): ContextMenuDomTarget {
  const anchor = element?.closest('a[href]')
  const dialogContent = element?.closest('[data-slot="dialog-content"]')
  const image = element?.closest('img')
  const linkUrl = anchor?.getAttribute('href')?.trim() ?? ''
  const editable = editableFrom(element)

  return {
    composer: captureComposerMenuTarget(editable),
    dialogPortalContainer: dialogContent instanceof HTMLElement ? dialogContent : null,
    editable,
    // A placeholder anchor is not a link the menu can act on.
    linkUrl: linkUrl === '#' ? '' : linkUrl,
    linkChat: linkSource(element),
    imageUrl: image instanceof HTMLImageElement ? image.currentSrc || image.src : '',
    onImage: Boolean(image),
    // An intact select-all of a windowed file preview copies its whole buffer,
    // not the rendered rows the DOM selection holds.
    selectionText: previewSelectAllText() ?? window.getSelection()?.toString().trim() ?? '',
    reply: replyMenuTarget(element, window.getSelection()?.toString().trim() ?? '', editable)
  }
}

/** True when `url` is something the in-app browser can render. */
export function isWebUrl(url: string): boolean {
  return /^https?:\/\//i.test(url)
}
