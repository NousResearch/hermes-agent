import { createContext, type ReactNode, useContext } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { CitationSource } from '@/lib/citation-sources'
import { ExternalLink } from '@/lib/external-link'
import { cn } from '@/lib/utils'

/** The card a citation shows on hover or keyboard focus: only what the reply's
 *  own `Sources` list said, so opening it costs no request (no title fetch, no
 *  site icon). */
function CitationCard({ source }: { source: CitationSource }) {
  const { t } = useI18n()

  return (
    <span className="flex max-w-80 flex-col gap-1 py-0.5 text-left" data-slot="citation-card">
      <span className="text-[0.7rem] text-muted-foreground">
        {t.citationLink.source} {source.id} · {source.host}
      </span>
      {source.title && <span className="font-medium leading-snug">{source.title}</span>}
      {source.excerpt && (
        <span className="flex flex-col gap-0.5 border-l-2 border-border/70 ps-2" data-slot="citation-excerpt">
          <span className="text-[0.7rem] text-muted-foreground">{t.citationLink.quoted}</span>
          <span className="leading-snug italic">“{source.excerpt}”</span>
        </span>
      )}
    </span>
  )
}

/** An inline `[n]` marker the reply's `Sources` list resolves: a real link to
 *  the listed page (Tab-focusable, Enter opens it like any chat link) that
 *  previews the entry on hover or keyboard focus. */
export function CitationLink({ className, source }: { className?: string; source: CitationSource }) {
  const { t } = useI18n()
  const name = source.title ? `${source.title} (${source.host})` : source.host

  return (
    <Tip hoverable label={<CitationCard source={source} />}>
      <ExternalLink
        aria-label={`${t.citationLink.source} ${source.id}: ${name}`}
        className={cn(
          'mx-px rounded-sm px-0.5 align-super text-[0.72em] font-medium no-underline tabular-nums',
          'focus-visible:outline-2 focus-visible:outline-ring',
          className
        )}
        data-citation-id={source.id}
        data-slot="citation-link"
        href={source.url}
      >
        [{source.id}]
      </ExternalLink>
    </Tip>
  )
}

/** The Sources list of the reply being rendered. A `#cite/<n>` link resolves
 *  only against this, never against anything the link itself carries. */
export const CitationSourcesContext = createContext<Map<string, CitationSource | null> | null>(null)

/** A `#cite/<n>` link: the citation when this reply lists a safe source for
 *  `n`, else the marker as plain text. */
export function ResolvedCitation({ children, id }: { children: ReactNode; id: string }) {
  const source = useContext(CitationSourcesContext)?.get(id)

  return source ? <CitationLink source={source} /> : <>{children}</>
}
