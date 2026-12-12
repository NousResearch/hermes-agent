import type { FC } from 'react'
import { Fragment, useMemo } from 'react'

import { DirectiveContent } from '@/components/assistant-ui/directive-content'
import { referenceRe } from '@/components/assistant-ui/reference-kinds'
import { cn } from '@/lib/utils'
import { useForcedTextDirection } from '@/store/text-direction'

// User messages should render the bare-minimum of markdown: backtick `code`
// spans, ``` fenced blocks, and `> ` quote blocks (quote-replies). We deliberately don't pull in the full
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

type TopSegment = FenceSegment | InlineSegment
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

interface QuoteSegment {
  kind: 'quote'
  text: string
}

interface ProseSegment {
  kind: 'prose'
  text: string
}

const QUOTE_LINE_RE = /^ {0,3}>/
const QUOTE_MARKER_RE = /^ {0,3}> ?/
const FENCE_LINE_RE = /^ {0,3}```/

/** Split text into runs of `> ` quote lines and the prose between them.
 *  Fence-aware: a `>` line inside an unquoted ``` block stays code. A quote is
 *  a block, so blank lines that only separated it from its neighbours are
 *  dropped rather than rendered as extra empty lines. */
export function splitQuotes(text: string): Array<ProseSegment | QuoteSegment> {
  const segments: Array<ProseSegment | QuoteSegment> = []
  let inFence = false

  for (const line of text.split('\n')) {
    const quoted = !inFence && QUOTE_LINE_RE.test(line)

    if (!quoted && FENCE_LINE_RE.test(line)) {
      inFence = !inFence
    }

    const kind = quoted ? 'quote' : 'prose'
    const body = quoted ? line.replace(QUOTE_MARKER_RE, '') : line
    const last = segments[segments.length - 1]

    if (last?.kind === kind) {
      last.text += `\n${body}`
    } else {
      segments.push({ kind, text: body })
    }
  }

  if (segments.length === 1) {
    return segments
  }

  return segments
    .map((segment, index): ProseSegment | QuoteSegment => {
      if (segment.kind === 'quote') {
        return segment
      }

      let body = segment.text

      if (index > 0) {
        body = body.replace(/^\n+/, '')
      }

      if (index < segments.length - 1) {
        body = body.replace(/\n+$/, '')
      }

      return { kind: 'prose', text: body }
    })
    .filter(segment => segment.kind === 'quote' || segment.text.trim())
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

export const UserMessageText: FC<UserMessageTextProps> = ({ className, text }) => (
  <span className={cn('block', className)} data-slot="aui_user-message-text">
    <MessageBlocks text={text} />
  </span>
)

/** Quote blocks render as a blockquote whose body goes back through here, so
 *  nested quotes and quoted code keep their formatting. */
const MessageBlocks: FC<{ text: string }> = ({ text }) => {
  const blocks = useMemo(() => splitQuotes(text), [text])

  return (
    <>
      {blocks.map((block, index) =>
        block.kind === 'quote' ? (
          <blockquote
            className="my-1 border-l-2 border-(--ui-stroke-secondary) pl-2.5 opacity-75"
            data-slot="aui_user-quote"
            key={`quote-${index}`}
          >
            <MessageBlocks text={block.text} />
          </blockquote>
        ) : (
          <ProseBlock key={`prose-${index}`} text={block.text} />
        )
      )}
    </>
  )
}

const ProseBlock: FC<{ text: string }> = ({ text }) => {
  const top = useMemo(() => splitFences(text), [text])

  return (
    <>
      {top.map((segment, segmentIndex) => {
        if (segment.kind === 'fence') {
          return (
            <pre
              className="my-1.5 max-w-full overflow-x-hidden whitespace-pre-wrap wrap-anywhere rounded-md border border-(--ui-stroke-tertiary) bg-[color-mix(in_srgb,currentColor_5%,transparent)] px-2.5 py-2 font-mono text-[0.86em] leading-snug"
              data-slot="aui_user-fence"
              key={`fence-${segmentIndex}`}
            >
              <code className="block whitespace-pre-wrap wrap-anywhere">{segment.code}</code>
            </pre>
          )
        }

        return (
          <Fragment key={`inline-${segmentIndex}`}>
            <InlineSegmentView text={segment.text} />
          </Fragment>
        )
      })}
    </>
  )
}

const InlineSegmentView: FC<{ text: string }> = ({ text }) => {
  const nodes = useMemo(() => splitInlineCode(text), [text])
  const textDirection = useForcedTextDirection()

  return (
    // styles.css bidi hook (#44150); whitespace-pre-line makes each line its own
    // UAX#9 paragraph so it resolves direction independently — unless the
    // reader picked an explicit Text direction, which every line then follows.
    <span className="wrap-anywhere block whitespace-pre-line" data-slot="aui_user-inline-text" dir={textDirection}>
      {nodes.map((node, nodeIndex) =>
        node.kind === 'inline-code' ? (
          <code
            className="mx-px rounded bg-[color-mix(in_srgb,currentColor_8%,transparent)] px-1 py-px font-mono text-[0.92em]"
            data-slot="aui_user-inline-code"
            key={`code-${nodeIndex}`}
          >
            {node.code}
          </code>
        ) : (
          // Pass plain-text bits through DirectiveContent so @file:/@url: chips
          // still render. DirectiveContent already preserves whitespace.
          <Fragment key={`text-${nodeIndex}`}>
            <DirectiveContent text={node.text} />
          </Fragment>
        )
      )}
    </span>
  )
}
