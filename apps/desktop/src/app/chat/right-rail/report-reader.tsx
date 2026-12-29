import { ChevronRight } from 'lucide-react'
import { type ReactNode, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import {
  CITATION_MARKER_RE,
  citationMarkerIds,
  type CitationSource,
  collectCitationSources,
  safeCitationUrl
} from '@/lib/citation-sources'
import { ExternalLink } from '@/lib/external-link'
import { cn } from '@/lib/utils'

import { previewSelectAllScopeProps } from './preview-select-all'
import { ReportOwnerRoute, useOwnerMessages } from './report-owner-messages'
import { type Retrieval, retrievalsBySource } from './report-retrievals'

// A cited report is a Markdown file that ends with a grounded `Sources` list
// (the bundled grounded-citations skill's shape). Beside its rendered preview
// the reader lists the headings and, for the section picked, the sources its
// paragraphs cite: the listed title, host and quote, plus which of this chat's
// own page loads reached that address (kind, time, outcome; never the
// payload). A plain note has no such list and renders as before.

const HEADING_SELECTOR = 'h1, h2, h3, h4'
// Table cells are prose blocks too: a report's comparison table cites per cell.
const BLOCK_SELECTOR = `${HEADING_SELECTOR}, p, li, td, th`
// Rendered code and math are never citation prose (`items[1]`, `$x[2]$`).
const NOT_PROSE_SELECTOR = 'code, pre, .katex, math'
const SOURCES_HEADING_RE = /^\s*sources:?\s*$/i
// Matches `@2xl/report` (42rem): narrower panes stack the outline above the document, folded.
const SIDE_BY_SIDE_PX = 672

interface CitingBlock {
  el: HTMLElement
  ids: string[]
  /** 1-based position among every paragraph of its section (subsections
   *  included), cited or not. */
  position: number
  snippet: string
}

interface ReportSection {
  blocks: number
  citing: CitingBlock[]
  heading: HTMLElement
  id: string
  level: number
  title: string
}

// Stands in for a code or math span, so `foo`x`[1]` reads as no marker here
// just as it does in the reply's Markdown.
const NOT_PROSE_GAP = '\uFFFC'

/** The preview stamps this on a link written as a bare numeric shortcut
 *  reference (`claim.[1]` beside a `[1]: url` Sources entry). */
export const REFERENCE_SHORTCUT_ATTR = 'data-reference-shortcut'

/** The marker a colon-form citation was written as (`[1]`), when `link` is a
 *  bare numeric shortcut reference whose destination is the listed source for
 *  every id it names; else null and the link stays authored text. */
function shortcutCitation(link: Element, sources: Map<string, CitationSource | null>): null | string {
  if (!link.hasAttribute(REFERENCE_SHORTCUT_ATTR)) {
    return null
  }

  const marker = `[${link.textContent ?? ''}]`
  const ids = citationMarkerIds(marker)
  const href = safeCitationUrl(link.getAttribute('href') ?? '')?.href

  return ids.length > 0 && ids.every(id => href !== undefined && sources.get(id)?.url === href) ? marker : null
}

/** A block's own prose: its text minus authored links, code and math spans
 *  and minus nested blocks (a sub-list item is read on its own). A colon-form
 *  citation link reads as its marker, in `text` and `snippet` alike. */
function proseText(el: HTMLElement, sources: Map<string, CitationSource | null>): { snippet: string; text: string } {
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT)
  const cited = new Set<Element>()
  let text = ''
  let snippet = ''

  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const parent = node.parentElement

    if (parent?.closest(BLOCK_SELECTOR) !== el) {
      continue
    }

    const value = node.nodeValue ?? ''
    const link = parent.closest('a')
    const marker = link ? shortcutCitation(link, sources) : null

    if (link && marker !== null) {
      // The whole marker once per link, however its label is split.
      if (!cited.has(link)) {
        cited.add(link)
        text += marker
        snippet += marker
      }
    } else if (link) {
      // Mask the label at equal width, retaining the closing Markdown boundary
      // so a following [2] still matches. Keep the original label for the tip.
      text += ']'.repeat(value.length)
      snippet += value
    } else if (parent.closest(NOT_PROSE_SELECTOR)) {
      text += NOT_PROSE_GAP
      snippet += ' '
    } else {
      text += value
      snippet += value
    }
  }

  return { snippet, text }
}

function blockEvidence(el: HTMLElement, sources: Map<string, CitationSource | null>) {
  const { snippet, text } = proseText(el, sources)
  const ids = new Set<string>()
  let start = 0
  let label = ''

  // Match once across formatting boundaries; use the same spans for the tip.
  for (const match of text.matchAll(CITATION_MARKER_RE)) {
    label += snippet.slice(start, match.index)
    start = match.index + match[0].length
    const listed = citationMarkerIds(match[0])

    if (listed.every(id => sources.get(id))) {
      listed.forEach(id => ids.add(id))
    }
  }

  return { ids: [...ids], snippet: (label + snippet.slice(start)).replace(/\s+/g, ' ').trim() }
}

function readSections(root: HTMLElement, sources: Map<string, CitationSource | null>): ReportSection[] {
  const sections: ReportSection[] = []

  for (const el of root.querySelectorAll<HTMLElement>(BLOCK_SELECTOR)) {
    if (el.matches(HEADING_SELECTOR)) {
      const title = el.textContent?.trim() ?? ''

      sections.push({ blocks: 0, citing: [], heading: el, id: el.id, level: Number(el.tagName.slice(1)), title })

      continue
    }

    const section = sections.at(-1)

    // A loose list item is read through its own paragraphs; a tight one keeps
    // its bare text even when a nested list under it is loose.
    if (!section || SOURCES_HEADING_RE.test(section.title) || (el.tagName === 'LI' && el.querySelector(':scope > p'))) {
      continue
    }

    const { ids, snippet } = blockEvidence(el, sources)

    section.blocks += 1

    if (ids.length > 0) {
      section.citing.push({
        el,
        ids,
        position: section.blocks,
        snippet
      })
    }
  }

  return sections.map(withSubsections)
}

/** A heading's section runs until the next heading at its level or above, so
 *  `## Density` also credits what its `### Findings` cites; a sibling or a
 *  parent's next section never leaks in. Positions keep counting through the
 *  subsections, in document order. */
function withSubsections(section: ReportSection, index: number, sections: ReportSection[]): ReportSection {
  const citing: CitingBlock[] = []
  let blocks = 0

  for (let next = index; next < sections.length; next += 1) {
    const part = sections[next]

    if (next > index && part.level <= section.level) {
      break
    }

    citing.push(...part.citing.map(block => ({ ...block, position: blocks + block.position })))
    blocks += part.blocks
  }

  return { ...section, blocks, citing }
}

/** Scroll to an element of the rendered report and hand it keyboard focus, so
 *  "back to the paragraph" lands exactly where the reader left. It stays marked
 *  until focus moves on. */
function revealBlock(el: HTMLElement) {
  el.scrollIntoView({ block: 'center' })
  el.tabIndex = -1
  el.dataset.reportFocus = 'true'
  el.addEventListener('blur', () => delete el.dataset.reportFocus, { once: true })
  el.focus({ preventScroll: true })
}

function formatTime(at: number): string {
  return new Date(at * 1000).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
}

/** Which of this chat's page loads reached a source, an honest "none" scoped
 *  to the loaded messages, or, when the owning chat's transcript isn't loaded
 *  (or only partly), no claim of absence. Reads found are always shown. */
function SourceRetrievals({ complete, retrievals }: { complete: boolean; retrievals: null | Retrieval[] }) {
  const { t } = useI18n()
  const copy = t.reportReader

  if (!retrievals) {
    return (
      <span className="text-[0.7rem] text-muted-foreground" data-slot="report-retrievals" data-state="unavailable">
        {copy.chatNotLoaded}
      </span>
    )
  }

  if (retrievals.length === 0) {
    return (
      <span
        className="text-[0.7rem] text-muted-foreground"
        data-slot="report-retrievals"
        data-state={complete ? 'none' : 'partial'}
      >
        {complete ? copy.notFetched : copy.partialNotFetched}
      </span>
    )
  }

  return (
    <span
      className="flex flex-wrap items-center gap-1 text-[0.7rem] text-muted-foreground"
      data-slot="report-retrievals"
    >
      {copy.fetched}
      {retrievals.map((retrieval, index) => (
        <span
          className={cn('rounded bg-muted px-1 text-foreground', retrieval.status === 'failed' && 'text-destructive')}
          data-quote-found={retrieval.quoteFound ? 'true' : undefined}
          data-retrieval-status={retrieval.status}
          key={index}
        >
          {copy.read}
          {retrieval.at ? ` · ${formatTime(retrieval.at)}` : ''}
          {retrieval.status === 'ok' ? '' : ` · ${copy[retrieval.status]}`}
          {retrieval.quoteFound ? ` · ${copy.quoteFound}` : ''}
        </span>
      ))}
    </span>
  )
}

function SectionEvidence({
  complete,
  retrievals,
  section,
  sources
}: {
  complete: boolean
  retrievals: Map<string, Retrieval[]> | null
  section: ReportSection
  sources: Map<string, CitationSource | null>
}) {
  const { t } = useI18n()
  const ids = [...new Set(section.citing.flatMap(block => block.ids))].sort((a, b) => Number(a) - Number(b))

  if (ids.length === 0) {
    return <p className="px-3 py-2 text-xs text-muted-foreground">{t.reportReader.noEvidence}</p>
  }

  return (
    <ul className="flex flex-col gap-2 px-3 py-2" data-slot="report-evidence">
      {ids.map(id => {
        const source = sources.get(id)!

        return (
          <li className="flex flex-col gap-1 text-xs" data-citation-id={id} key={id}>
            <ExternalLink className="font-medium leading-snug" href={source.url}>
              [{id}] {source.title || source.host}
            </ExternalLink>
            <span className="text-[0.7rem] text-muted-foreground">{source.host}</span>
            {source.excerpt && (
              <span className="border-l-2 border-border/70 ps-2 leading-snug italic">“{source.excerpt}”</span>
            )}
            <SourceRetrievals complete={complete} retrievals={retrievals && (retrievals.get(id) ?? [])} />
            <span className="flex flex-wrap items-center gap-1 text-[0.7rem] text-muted-foreground">
              {t.reportReader.citedIn}
              {section.citing
                .filter(block => block.ids.includes(id))
                .map(block => (
                  <Tip key={block.position} label={block.snippet}>
                    <button
                      aria-label={`${t.reportReader.goToParagraph} ${block.position}`}
                      className="rounded border border-border/70 px-1 text-foreground hover:bg-muted"
                      data-slot="report-cited-paragraph"
                      onClick={() => revealBlock(block.el)}
                      type="button"
                    >
                      ¶ {block.position}
                    </button>
                  </Tip>
                ))}
            </span>
          </li>
        )
      })}
    </ul>
  )
}

/** A rendered Markdown file. Only a cited report (one whose Sources list
 *  names a linkable source) mounts the reader and reads its owning chat; a
 *  plain note renders as before and never subscribes to any transcript. */
export function ReportReader({ children, sessionId, text }: { children: ReactNode; sessionId?: string; text: string }) {
  const sources = useMemo(() => collectCitationSources(text), [text])
  const isReport = useMemo(() => [...sources.values()].some(Boolean), [sources])

  if (!isReport) {
    return <>{children}</>
  }

  return (
    <CitedReport sessionId={sessionId} sources={sources}>
      {children}
    </CitedReport>
  )
}

function CitedReport({
  children,
  sessionId,
  sources
}: {
  children: ReactNode
  sessionId?: string
  sources: Map<string, CitationSource | null>
}) {
  const { t } = useI18n()
  const transcript = useOwnerMessages(sessionId, useContext(ReportOwnerRoute))
  const messages = transcript?.messages ?? null
  const complete = transcript?.complete ?? false
  const retrievals = useMemo(() => messages && retrievalsBySource(messages, sources), [messages, sources])
  const docRef = useRef<HTMLDivElement | null>(null)
  const [sections, setSections] = useState<ReportSection[]>([])
  const [selectedId, setSelectedId] = useState<null | string>(null)
  const rootRef = useRef<HTMLDivElement | null>(null)
  const [open, setOpen] = useState(false)

  const refresh = useCallback(() => {
    if (docRef.current) {
      setSections(readSections(docRef.current, sources))
    }
  }, [sources])

  // Streamdown paints asynchronously (lazy code/math blocks), so re-read the
  // headings whenever the rendered document changes.
  useEffect(() => {
    const root = docRef.current

    if (!root) {
      return
    }

    refresh()
    const observer = new MutationObserver(refresh)

    observer.observe(root, { childList: true, subtree: true })

    return () => observer.disconnect()
  }, [refresh])

  // Open beside a wide preview; folded above a narrow one, where it would squeeze the text.
  useLayoutEffect(() => {
    if ((rootRef.current?.offsetWidth ?? 0) >= SIDE_BY_SIDE_PX) {
      setOpen(true)
    }
  }, [])

  const outline = sections.filter(section => section.id)
  const selected = outline.find(section => section.id === selectedId) ?? null

  return (
    // ⌘A from the outline or evidence selects the document, never the whole window.
    <div
      className="@container/report h-full min-h-0"
      data-slot="report-reader"
      ref={rootRef}
      {...previewSelectAllScopeProps}
    >
      <div className="flex h-full min-h-0 flex-col @2xl/report:flex-row">
        {/* Not a scroller: the document's own Select All scroller fills it. */}
        <div
          className="min-h-0 min-w-0 flex-1 [&_[data-report-focus]]:rounded-sm [&_[data-report-focus]]:bg-primary/10 [&_[data-report-focus]]:outline-2 [&_[data-report-focus]]:outline-offset-2 [&_[data-report-focus]]:outline-primary/40"
          ref={docRef}
        >
          {children}
        </div>
        <aside
          aria-label={t.reportReader.outline}
          className={cn(
            'order-first flex max-h-[45%] shrink-0 flex-col overflow-hidden border-b border-border/60',
            '@2xl/report:order-last @2xl/report:max-h-none @2xl/report:w-56 @2xl/report:border-b-0 @2xl/report:border-l'
          )}
        >
          <button
            aria-expanded={open}
            className="flex items-center gap-1 px-3 py-1.5 text-left text-[0.68rem] font-semibold uppercase tracking-wide text-muted-foreground hover:text-foreground"
            data-slot="report-outline-toggle"
            onClick={() => setOpen(value => !value)}
            type="button"
          >
            <ChevronRight className={cn('size-3 transition-transform', open && 'rotate-90')} />
            {t.reportReader.outline}
          </button>
          {open && (
            <div className="min-h-0 flex-1 overflow-auto">
              <nav className="flex flex-col px-1.5 pb-2" data-slot="report-outline">
                {outline.map(section => (
                  <button
                    aria-current={section.id === selectedId ? 'location' : undefined}
                    className={cn(
                      'truncate rounded px-1.5 py-0.5 text-left text-xs hover:bg-muted',
                      section.id === selectedId && 'bg-muted font-medium'
                    )}
                    data-heading-id={section.id}
                    key={section.id}
                    onClick={() => {
                      setSelectedId(section.id)
                      revealBlock(section.heading)
                    }}
                    style={{ paddingInlineStart: `${0.375 + (section.level - 1) * 0.625}rem` }}
                    type="button"
                  >
                    {section.title}
                  </button>
                ))}
              </nav>
              {selected && (
                <section className="border-t border-border/60" data-slot="report-section-evidence">
                  <h3 className="px-3 pt-2 text-[0.68rem] font-semibold uppercase tracking-wide text-muted-foreground">
                    {t.reportReader.evidence}
                  </h3>
                  <SectionEvidence complete={complete} retrievals={retrievals} section={selected} sources={sources} />
                </section>
              )}
            </div>
          )}
        </aside>
      </div>
    </div>
  )
}
