/** Set on a chat surface while a `chat.empty` contributor renders into its empty transcript. */
export const CHAT_EMPTY_OWNED_ATTR = 'data-chat-empty-owned'

const CHAT_SURFACE = '[data-chat-surface]'

// `:empty` semantics: comments and processing instructions do not count as content.
const isContent = (node: Node) => node.nodeType === Node.ELEMENT_NODE || node.nodeType === Node.TEXT_NODE

/**
 * Mirror "the empty-state host is not `:empty`" onto its chat surface. A React 19 callback ref:
 * the returned cleanup runs when the host unmounts.
 *
 * The landing composer used to read that from the surface with
 * `[data-chat-landing]:where(:not(:has([data-chat-empty-host]:not(:empty)))) [data-slot=composer-dock]`.
 * A negated `:has()` followed by a descendant combinator makes Blink re-check the surface on
 * every child mutation below it, and the chat surface is an ancestor of the composer: each
 * keystroke restyled the whole transcript (about 20 ms per key on a 350-message thread).
 * Contributors decide on their own clock whether to render, so presence is only knowable from
 * the DOM; one childList observer on the small host replaces the selector.
 */
export function bindChatEmptyOwner(host: HTMLElement | null): () => void {
  const surface = host?.closest<HTMLElement>(CHAT_SURFACE)

  if (!host || !surface) {
    return () => undefined
  }

  const sync = () => surface.toggleAttribute(CHAT_EMPTY_OWNED_ATTR, Array.from(host.childNodes).some(isContent))
  const observer = new MutationObserver(sync)

  sync()
  observer.observe(host, { childList: true })

  return () => {
    observer.disconnect()
    surface.removeAttribute(CHAT_EMPTY_OWNED_ATTR)
  }
}
