import { COMPOSER_AREAS, type ComposerDraft, type ComposerMiddleware } from '@/app/chat/composer/contrib'
import { registry } from '@/contrib'

import { $quoteStack, clearQuoteStack, composeQuotedMessage } from './quote-stack'

/**
 * `composer.middleware` contribution that turns the pending quote stack + the
 * typed request into ONE outgoing message.
 *
 * Registered as a data contribution, so it runs inside the composer's existing
 * middleware chain (see `runComposerMiddleware`) — no change to the send path
 * itself. When the stack is empty it is a byte-identical pass-through, so the
 * feature is inert until the user actually quotes something.
 */
const quoteMiddleware: ComposerMiddleware = {
  handler: (draft: ComposerDraft): ComposerDraft => {
    const quotes = $quoteStack.get()

    // Nothing pending: pass the draft through untouched.
    if (quotes.length === 0) {
      return draft
    }

    const composed = composeQuotedMessage(quotes, draft.text)

    // Quotes present but nothing composed (shouldn't happen) — don't eat the send.
    if (!composed) {
      return draft
    }

    // The stack is consumed by this send; the tray clears with it.
    clearQuoteStack()

    // `text` is what the agent receives; leave `userText`/`attachments` alone so
    // the chat keeps showing/sending attachments as usual.
    return { ...draft, text: composed }
  }
}

/** Idempotent self-registration; returns the disposer so tests can clean up. */
export function registerQuoteMiddleware(): () => void {
  return registry.register({
    area: COMPOSER_AREAS.middleware,
    data: quoteMiddleware,
    id: 'quote:compose'
  })
}