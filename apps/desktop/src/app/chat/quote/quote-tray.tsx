/**
 * The quote tray — the pending stack of quoted fragments from assistant
 * replies, rendered above the composer input through the `composer.top`
 * banner strip (the same area plugins contribute to).
 *
 * Every row shows the fragment, its OWN comment field, and a remove button.
 * The tray never touches the composer draft: quotes are folded into the
 * outgoing message by the `quote:compose` middleware at send time, so adding
 * or removing rows here cannot disturb what the user has typed.
 */
import { useStore } from '@nanostores/react'

import { COMPOSER_AREAS } from '@/app/chat/composer/contrib'
import { registry } from '@/contrib'
import { useI18n } from '@/i18n'
import { XIcon } from '@/lib/icons'

import { $quoteStack, removeQuote, setQuoteComment } from './quote-stack'

export function QuoteTray() {
  const quotes = useStore($quoteStack)
  const { t } = useI18n()

  if (quotes.length === 0) {
    return null
  }

  return (
    <section
      aria-label="quoted fragments"
      className="flex flex-col gap-1.5 rounded-md border border-(--ui-stroke-tertiary) bg-(--ui-bg-secondary) px-2 py-1.5 text-xs"
      data-slot="quote-tray"
    >
      {quotes.map(quote => (
        <div className="flex min-w-0 items-start gap-1.5" data-quote-entry={quote.id} key={quote.id}>
          <div className="min-w-0 flex-1">
            <div className="line-clamp-2 border-l-2 border-(--ui-stroke-secondary) pl-2 text-(--ui-text-secondary)">
              {quote.text}
            </div>
            <input
              aria-label={t.quote.commentPlaceholder}
              className="mt-1 w-full rounded border border-(--ui-stroke-tertiary) bg-transparent px-1.5 py-0.5 text-(--ui-text-primary) outline-hidden placeholder:text-(--ui-text-tertiary) focus:border-(--ui-stroke-secondary)"
              onChange={event => setQuoteComment(quote.id, event.target.value)}
              placeholder={t.quote.commentPlaceholder}
              value={quote.comment}
            />
          </div>
          <button
            aria-label={t.quote.remove}
            className="mt-0.5 shrink-0 rounded p-0.5 text-(--ui-text-tertiary) hover:text-(--ui-text-primary)"
            onClick={() => removeQuote(quote.id)}
            type="button"
          >
            <XIcon className="size-3.5" />
          </button>
        </div>
      ))}
    </section>
  )
}

/** Registers the tray in the composer's top banner strip. Idempotent by
 * contribution id; returns the disposer so tests can clean up. */
export function registerQuoteTray(): () => void {
  return registry.register({
    area: COMPOSER_AREAS.top,
    id: 'quote:tray',
    render: () => <QuoteTray />
  })
}