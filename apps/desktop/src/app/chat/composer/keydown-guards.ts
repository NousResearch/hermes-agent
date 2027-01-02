import type { KeyboardEvent } from 'react'

import { runComposerKeydown } from './contrib'

/** Keys the composer swallows before its editing branches: PageUp/PageDown
 *  (they would scroll the chat layout — #49978) and an Enter that still carries
 *  keyCode 229 (a macOS/3rd-party IME commit, not a send). */
export function composerSwallowsKeydown(event: KeyboardEvent<HTMLDivElement>): boolean {
  // PageUp/PageDown: the composer is a single-line contentEditable — these
  // keys have no text-editing purpose, and letting their default bubble to
  // the browser's scroll-the-nearest-scrollable-ancestor behavior breaks the
  // chat layout in the desktop pane tree (large blank area, sidebar pushed
  // off-screen — #49978). Swallow the default here; the global
  // conversation.scrollPageUp/Down keybind turns the intent into an
  // explicit, focused-transcript page instead.
  if (event.key === 'PageUp' || event.key === 'PageDown') {
    event.preventDefault()

    return true
  }

  // macOS Chinese IME (and some 3rd-party IMEs on Windows) emit Enter with
  // keyCode 229 (legacy VK_PROCESSKEY) while isComposing is already false.
  // The compositionend has fired but the keydown still carries 229, signalling
  // "this Enter is an IME commit, not a user send".  If we let it through,
  // the message fires before the committed text is fully in the DOM.
  if (event.key === 'Enter' && event.keyCode === 229) {
    return true
  }

  return false
}

/** Offer a keydown to the plugin `composer.keydown` seam (#170448). Returns true
 *  when a handler claimed the key — the caller then stops handling it. */
export function pluginClaimsComposerKey(
  event: KeyboardEvent<HTMLDivElement>,
  sessionId: null | string | undefined
): boolean {
  if (!runComposerKeydown({ event: event.nativeEvent, sessionId: sessionId ?? null })) {
    return false
  }

  event.preventDefault()

  return true
}
