import type { FC, ReactNode } from 'react'
import { Fragment, useMemo } from 'react'

import { DirectiveBody, splitDirectiveContent } from '@/components/assistant-ui/directive-content'
import { referenceRe } from '@/components/assistant-ui/reference-kinds'
import { cn } from '@/lib/utils'
import { useEditorTextDirection } from '@/store/text-direction'

// User messages should render the bare-minimum of markdown: backtick `code`
// spans and ``` fenced blocks. We deliberately don't pull in the full
// assistant Markdown pipeline (Streamdown + KaTeX + syntax highlighter)
// because user input rarely contains structured docs and the heavy pipeline
// adds a lot of runtime cost per bubble.
//
// Directive chips (`@file:`, `@image:`, ...) still resolve via DirectiveContent
// inside the plain-text segments.

interface FenceSegment {
  kind: 'fence'
  code: string
  lang: string | null
}

interface InlineSegment {
  kind: 'inline'
  text: string
}

interface InlineCodeSegment {
  kind: 'inline-code'
  code: string
}

interface InlineTextSegment {
  kind: 'inline-text'
  text: string
}

interface QuoteSegment {
  kind: 'quote'
  text: string
}

type TopSegment = FenceSegment | InlineSegment | QuoteSegment
type InlineNode = InlineCodeSegment | InlineTextSegment

const FENCE_RE = /```([^\n`]*)\n([\s\S]*?)```/g

// Greedy backtick run length so ``code with `backticks` inside`` works.
const INLINE_CODE_RE = /(`+)([^`\n][\s\S]*?)\1/g

// A directive's value is BACKTICK-QUOTED whenever it needs to be (`@url:`
// always, and any path with a space), so the inline-code scanner would claim
// those backticks first and split one reference into a bare `@url:` plus a code
// span — the composer's chip, flattened on send. Directives win: this is syntax
// the composer wrote, not something the user typed as code.

/** Inline-code matches that don't overlap a directive, so a quoted directive
 *  value reaches DirectiveContent whole. */
function inlineCodeOutsideDirectives(text: string): RegExpMatchArray[] {
  const directives = Array.from(text.matchAll(referenceRe())).map(match => ({
    start: match.index ?? 0,
    end: (match.index ?? 0) + match[0].length
  }))

  return Array.from(text.matchAll(INLINE_CODE_RE)).filter(match => {
    const start = match.index ?? 0
    const end = start + match[0].length

    return !directives.some(directive => start < directive.end && end > directive.start)
  })
}

/** Set runs of `> ` lines (a reply's quoted passages) apart from the prose. Quotes come first, so a code
 *  block inside a quoted passage stays in it; `> ` inside the user's own code block is code. */
function splitTop(text: string): TopSegment[] {
  if (!/^> /m.test(text)) {
    return splitFences(text)
  }

  const runs: { lines: string[]; quote: boolean }[] = []
  let fenced = false

  for (const line of text.split('\n')) {
    const quote = !fenced && (line.startsWith('> ') || (line === '>' && Boolean(runs.at(-1)?.quote)))
    fenced = line.startsWith('```') ? !fenced : fenced

    if (runs.at(-1)?.quote === quote) {
      runs.at(-1)!.lines.push(line)
    } else {
      runs.push({ lines: [line], quote })
    }
  }

  return runs.flatMap(({ lines, quote }): TopSegment[] => {
    if (quote) {
      return [{ kind: 'quote', text: lines.map(line => line.slice(2)).join('\n') }]
    }

    // The blank lines around a quote are its margins.
    const prose = lines.join('\n').replace(/^\n+|\n+$/g, '')

    return prose ? splitFences(prose) : []
  })
}

function splitFences(text: string): TopSegment[] {
  const segments: TopSegment[] = []
  let cursor = 0

  for (const match of text.matchAll(FENCE_RE)) {
    const start = match.index ?? 0

    if (start > cursor) {
      segments.push({ kind: 'inline', text: text.slice(cursor, start) })
    }

    segments.push({
      kind: 'fence',
      lang: (match[1] || '').trim() || null,
      code: match[2] ?? ''
    })
    cursor = start + match[0].length
  }

  if (cursor < text.length) {
    segments.push({ kind: 'inline', text: text.slice(cursor) })
  }

  return segments
}

function splitInlineCode(text: string): InlineNode[] {
  const nodes: InlineNode[] = []
  let cursor = 0

  for (const match of inlineCodeOutsideDirectives(text)) {
    const start = match.index ?? 0

    if (start > cursor) {
      nodes.push({ kind: 'inline-text', text: text.slice(cursor, start) })
    }

    nodes.push({ kind: 'inline-code', code: match[2] })
    cursor = start + match[0].length
  }

  if (cursor < text.length) {
    nodes.push({ kind: 'inline-text', text: text.slice(cursor) })
  }

  return nodes
}

interface UserMessageTextProps {
  text: string
  className?: string
}

export const UserMessageText: FC<UserMessageTextProps> = ({ className, text }) =>
  useMemo(() => renderUserMessageText({ className, text }).body, [className, text])

/**
 * The prompt body plus, when `separateMedia` is set, the media rows it holds.
 * A user bubble renders its text inside the edit button, so its photos and
 * players have to come out of the text and render below the bubble instead:
 * a thumbnail inside the button opens the editor, not the photo (#176926).
 * Splitting here (on plain text, before code spans are cut away) keeps a ref
 * written in a fence or inline code as code, never as an attachment.
 */
export function renderUserMessageText({
  className,
  separateMedia,
  text
}: UserMessageTextProps & { separateMedia?: boolean }): { body: ReactNode; media: ReactNode[] } {
  const media: ReactNode[] = []

  const body = (
    <span className={cn('block', className)} data-slot="aui_user-message-text">
      {splitTop(text).map((segment, segmentIndex) => {
        if (segment.kind === 'fence') {
          return (
            <pre
              className="my-1.5 max-w-full overflow-x-hidden whitespace-pre-wrap wrap-anywhere rounded-md border border-(--ui-stroke-tertiary) bg-[color-mix(in_srgb,currentColor_5%,transparent)] px-2.5 py-2 font-mono text-[0.86em] leading-snug"
              data-slot="aui_user-fence"
              dir="ltr"
              key={`fence-${segmentIndex}`}
            >
              <code className="block whitespace-pre-wrap wrap-anywhere" dir="ltr">
                {segment.code}
              </code>
            </pre>
          )
        }

        if (segment.kind === 'quote') {
          return (
            <span
              className="my-1 block border-s-2 border-(--ui-accent) ps-2 text-(--ui-text-secondary) whitespace-pre-wrap wrap-anywhere"
              data-slot="aui_user-quote"
              dir="auto"
              key={`quote-${segmentIndex}`}
            >
              {segment.text}
            </span>
          )
        }

        return (
          <InlineSegmentView key={`inline-${segmentIndex}`}>
            {splitInlineCode(segment.text).map((node, nodeIndex) => {
              if (node.kind === 'inline-code') {
                return (
                  <code
                    className="mx-px rounded bg-[color-mix(in_srgb,currentColor_8%,transparent)] px-1 py-px font-mono text-[0.92em]"
                    data-slot="aui_user-inline-code"
                    dir="ltr"
                    key={`code-${nodeIndex}`}
                  >
                    {node.code}
                  </code>
                )
              }

              const { media: row, segments } = splitDirectiveContent(node.text)

              if (row) {
                media.push(<Fragment key={`media-${segmentIndex}-${nodeIndex}`}>{row}</Fragment>)
              }

              // Pass plain-text bits through the directive body so @file:/@url:
              // chips still render. It already preserves whitespace.
              return (
                <DirectiveBody key={`text-${nodeIndex}`} segments={segments}>
                  {separateMedia ? undefined : row}
                </DirectiveBody>
              )
            })}
          </InlineSegmentView>
        )
      })}
    </span>
  )

  return { body, media }
}

const InlineSegmentView: FC<{ children: ReactNode }> = ({ children }) => {
  const textDirection = useEditorTextDirection()

  return (
    // Auto resolves each line from its first strong character (styles.css keeps
    // `unicode-bidi: plaintext`); an explicit RTL/LTR reading choice stamps its
    // own `dir` and every line follows it. Never undefined: `dir="auto"` is the
    // attribute-level contract browsers use for the bubble's own box direction.
    <span
      className="wrap-anywhere block whitespace-pre-line"
      data-slot="aui_user-inline-text"
      dir={textDirection}
    >
      {children}
    </span>
  )
}
