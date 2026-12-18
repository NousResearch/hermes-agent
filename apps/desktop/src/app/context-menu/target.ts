/**
 * What a right-click landed on, resolved from the DOM.
 *
 * One resolver so every surface agrees on ownership. Order encodes priority:
 * an editable wins over the link wrapping it (the caret is where the user is
 * working), a link wins over the image inside it for the LINK section — the
 * image section still appears because the target carries both.
 */

import type { ComposerTarget } from '@/app/chat/composer/focus'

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
  /** Source URL of the clicked image, when the click landed on one. */
  imageUrl: string
  /** True when the click landed on an `<img>` (imageUrl may still be empty
   *  for a broken image; Copy image works through coordinates either way). */
  onImage: boolean
  /** Composer that owns the transcript the selection starts in, when the
   *  selection is message text: where a quote-reply of it should land. */
  replyTarget: ComposerTarget | null
  /** The live selection's text at the moment of the click. */
  selectionText: string
}

const MESSAGE_ROOT = '[data-slot="aui_assistant-message-root"], [data-slot="aui_user-message-root"]'

/** The composer a quote of the current selection belongs to: the
 *  `data-composer-target` of the chat surface (main chat or session tile)
 *  whose transcript the selection starts in. Null outside message text. */
function selectionReplyTarget(editable: HTMLElement | null): ComposerTarget | null {
  const selection = window.getSelection()

  if (editable || !selection || selection.isCollapsed || !selection.rangeCount) {
    return null
  }

  const start = selection.getRangeAt(0).startContainer
  const element = start instanceof Element ? start : start.parentElement

  if (!element?.closest(MESSAGE_ROOT)) {
    return null
  }

  const surface = element.closest<HTMLElement>('[data-composer-target]')

  return surface?.dataset.composerTarget || null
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
    imageUrl: image instanceof HTMLImageElement ? image.currentSrc || image.src : '',
    onImage: Boolean(image),
    replyTarget: selectionReplyTarget(editable),
    selectionText: window.getSelection()?.toString().trim() ?? ''
  }
}

/** True when `url` is something the in-app browser can render. */
export function isWebUrl(url: string): boolean {
  return /^https?:\/\//i.test(url)
}
