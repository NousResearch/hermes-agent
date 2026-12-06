import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'


/**
 * `::widget{id="w_…" alt="…"}` — the app-widgets plugin's card directive.
 *
 * The phone draws these; this app draws none, and an unclaimed directive name
 * stays the raw source text (see `transcript-directives.ts`). That was fine
 * while every reply was written for whichever surface asked. It stopped being
 * fine when a chat read on the phone and then on the desktop showed the card's
 * directive as literal `::widget{…}`: the transcript is one artifact, read by
 * whichever device happens to be open, so the stored form has to survive both.
 *
 * So the desktop claims the name and renders the card's own summary — `alt` is
 * authored to stand alone, and it is all a reader without a payload can honestly
 * say. The card itself is still in the app; this is the card's sentence, said
 * here rather than not at all.
 *
 * Deliberately no fetch: a payload request per widget in a replayed transcript
 * would hammer the gateway for a surface that cannot draw the result anyway.
 * If this app ever renders real cards, replace this renderer, not the claim.
 */
interface WidgetDirectiveProps {
  attrs: Readonly<Record<string, string>>
  streaming: boolean
}

export function WidgetDirective({ attrs, streaming }: WidgetDirectiveProps) {
  const alt = (attrs.alt ?? '').trim()
  const id = (attrs.id ?? '').trim()

  // A directive with neither a summary nor an id has nothing to show; saying
  // "widget" over an empty box is noise, and the raw text is worse.
  if (alt === '' && id === '') {
    return null
  }

  return (
    <span
      className={`${WIDGET_SHELL_CLASS} not-prose my-1.5 block`}
      data-slot="aui_widget_alt"
      title={id === '' ? undefined : `widget ${id}`}
    >
      <span className="block text-sm text-(--foreground)">{alt === '' ? `Widget ${id}` : alt}</span>
      <span className="mt-1 block text-xs text-(--muted-foreground)">
        {streaming ? 'Card — drawing…' : 'Card — open this chat in the Hermes app to see it'}
      </span>
    </span>
  )
}
