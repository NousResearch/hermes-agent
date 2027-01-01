import type { FC, ReactNode } from 'react'
import { Fragment, useMemo } from 'react'

import { DirectiveBody, splitDirectiveContent } from '@/components/assistant-ui/directive-content'
import { referenceRe } from '@/components/assistant-ui/reference-kinds'
import { proseLanguage } from '@/lib/prose-language'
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

// Fence delimiters must own their line: a fence INSIDE a blockquote arrives
// with a `> ` prefix, and an unanchored pattern would claim it and leak the
// quote markers into the code.
const FENCE_RE = /^[ \t]{0,3}```([^\n`]*)\n([\s\S]*?)^[ \t]{0,3}```[^\S\n]*(?=\n|$)/gm

// A Markdown blockquote line: up to three spaces, `>`, one optional space.
const QUOTE_LINE_RE = /^[ \t]{0,3}>[ ]?/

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

/** Group runs of blockquote-prefixed lines, then parse their unquoted contents. */
function splitQuotes(text: string): TopSegment[] {
  if (!text.includes('>')) {
    return text ? [{ kind: 'inline', text }] : []
  }

  const segments: TopSegment[] = []
  let inline: string[] = []
  let quoted: string[] = []

  const flushInline = () => {
    if (inline.length > 0) {
      segments.push({ kind: 'inline', text: inline.join('\n') })
      inline = []
    }
  }

  const flushQuote = () => {
    if (quoted.length > 0) {
      segments.push({ kind: 'quote', text: quoted.join('\n') })
      quoted = []
    }
  }

  for (const line of text.split('\n')) {
    if (QUOTE_LINE_RE.test(line)) {
      flushInline()
      quoted.push(line.replace(QUOTE_LINE_RE, ''))
    } else {
      flushQuote()
      inline.push(line)
    }
  }

  flushQuote()
  flushInline()

  return segments
}

function splitFences(text: string): TopSegment[] {
  const segments: TopSegment[] = []
  let cursor = 0

  for (const match of text.matchAll(FENCE_RE)) {
    const start = match.index ?? 0

    if (start > cursor) {
      segments.push(...splitQuotes(text.slice(cursor, start)))
    }

    segments.push({
      kind: 'fence',
      lang: (match[1] || '').trim() || null,
      code: match[2] ?? ''
    })
    cursor = start + match[0].length
  }

  if (cursor < text.length) {
    segments.push(...splitQuotes(text.slice(cursor)))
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
      {splitFences(text).map((segment, segmentIndex) => {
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
          const inner = renderUserMessageText({ className, separateMedia, text: segment.text })

          media.push(<Fragment key={`quote-media-${segmentIndex}`}>{inner.media}</Fragment>)

          return (
            <blockquote
              className="my-1.5 border-s-2 border-(--ui-stroke-tertiary) ps-2.5 italic text-muted-foreground/85"
              data-slot="aui_user-quote"
              dir="auto"
              key={`quote-${segmentIndex}`}
            >
              {inner.body}
            </blockquote>
          )
        }

        return (
          <InlineSegmentView key={`inline-${segmentIndex}`} lang={proseLanguage(typedProse(segment.text))}>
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

/** The words the user typed, line by line: no inline code, no reference chips. */
const typedProse = (text: string): string[] =>
  splitInlineCode(text).flatMap(node => {
    if (node.kind === 'inline-code') {
      return node.code.includes('\n') ? ['\n'] : []
    }

    const { media, segments } = splitDirectiveContent(node.text)

    return [...segments.flatMap(segment => (segment.kind === 'text' ? [segment.text] : [])), media ? '\n' : '']
  })

const InlineSegmentView: FC<{ children: ReactNode; lang?: string }> = ({ children, lang }) => {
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
      lang={lang}
    >
      {children}
    </span>
  )
}
