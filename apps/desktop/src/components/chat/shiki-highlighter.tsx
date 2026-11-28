'use client'

import type { SyntaxHighlighterProps } from '@assistant-ui/react-streamdown'
import { type FC, lazy, Suspense, useMemo } from 'react'

import { hasHttpUrlHost } from '@/app/chat/composer/url-refs'
import { referenceRe, unquoteReferenceValue } from '@/components/assistant-ui/reference-kinds'
import { CodeCard, CodeCardBody } from '@/components/chat/code-card'
// Theme constants live in shiki-config (dependency-free) so the lazy shiki
// chunk can import them without pulling this module into the shiki bundle.
import { SHIKI_COLOR_REPLACEMENTS } from '@/components/chat/shiki-config'
import { CopyButton } from '@/components/ui/copy-button'
import { useI18n } from '@/i18n'
import { isLikelyProseCodeBlock, shouldWrapCodeBlock } from '@/lib/markdown-code'

import type { CachedShikiBlockProps } from './shiki-block'
import { isChunkLoadError, ShikiChunkBoundary } from './shiki-chunk-boundary'
import { PlainShiki } from './shiki-plain'
export { SHIKI_COLOR_REPLACEMENTS, SHIKI_THEME } from '@/components/chat/shiki-config'

/**
 * Streamdown's code adapter renders header + body as inline siblings, so we
 * own the wrapping `<CodeCard>` here and neutralize the upstream
 * `data-streamdown="code-block"` chrome from styles.css. The card is
 * background-only — no header row, no language label — so a fence reads as a
 * tinted slab of the reply; copy is a hover-reveal control in the corner.
 *
 * The heavy lifting lives in the lazy `shiki-block` chunk (full bundle so all
 * `bundledLanguages` work; theme switches follow the document `color-scheme`
 * via `defaultColor="light-dark()"`), and its output is cached by content so
 * warm-session switches never re-tokenize unchanged blocks (#95595).
 */
interface HermesSyntaxHighlighterProps extends SyntaxHighlighterProps {
  defer?: boolean
}

const MAX_HIGHLIGHT_CHARS = 150_000
const MAX_HIGHLIGHT_LINES = 3_000
const CHUNK_LINES = 200
const EST_LINE_PX = 16

// A rejected `import('./shiki-block')` re-throws at render time, past
// Suspense (which only covers the pending state), to the nearest boundary —
// for chat messages that's `markdown-render` (markdown-text.tsx), whose
// fallback degrades the WHOLE reply to a raw-Markdown panel because one fence
// couldn't load its highlighter (#95995: 229 such catches in the reporter's
// desktop.log, all `Failed to fetch dynamically imported module:
// …shiki-block-Dcm1B2nM.js`). Chunk-load failures get exactly one retry —
// some are transient (renderer suspending mid-fetch, asar unpack racing the
// first highlight) — and ShikiChunkBoundary below degrades any persistent
// failure to plain code instead of letting it take the message down.
function importShikiBlock() {
  return import('./shiki-block').catch((error: unknown) => {
    if (isChunkLoadError(error)) {
      return import('./shiki-block')
    }

    throw error
  })
}

// shiki (and through it the multi-MB grammar/theme/wasm bundle) is the
// heaviest dependency in the renderer. `shiki-block.tsx` is its only static
// importer, so this lazy() is the single seam that keeps shiki out of the
// entry chunk — it loads on the first highlighted code block, not at boot.
// The lazy module is cache-aware (#95595): unchanged blocks paint from a
// content-keyed cache instead of re-tokenizing on every mount.
const ShikiBlock = lazy(importShikiBlock)

/** Suspends on first use and renders the code as plain preformatted text
 *  until the shiki chunk arrives. Highlighted output is cached by
 *  (theme, language, code), so revisits never re-tokenize (#95595).
 *
 *  A chunk that fails to LOAD (as opposed to render) is caught locally: the
 *  fence degrades to the same plain block the Suspense fallback shows, the
 *  warn in ShikiChunkBoundary keeps desktop.log diagnosable, and the rest of
 *  the message keeps rendering through Streamdown (#95995). */
export const LazyShiki: FC<CachedShikiBlockProps> = ({ language, code, theme, colorReplacements }) => (
  <ShikiChunkBoundary fallback={<PlainShiki code={code} />}>
    <Suspense fallback={<PlainShiki code={code} />}>
      <ShikiBlock code={code} colorReplacements={colorReplacements} language={language} theme={theme} />
    </Suspense>
  </ShikiChunkBoundary>
)

export function exceedsHighlightBudget(code: string): boolean {
  if (code.length > MAX_HIGHLIGHT_CHARS) {
    return true
  }

  let lines = 1
  let idx = code.indexOf('\n')

  while (idx !== -1) {
    if ((lines += 1) > MAX_HIGHLIGHT_LINES) {
      return true
    }

    idx = code.indexOf('\n', idx + 1)
  }

  return false
}

interface CodeChunk {
  text: string
  lines: number
}

export function chunkByLines(code: string, perChunk: number): CodeChunk[] {
  const lines = code.split('\n')

  if (lines.length <= perChunk) {
    return [{ text: code, lines: lines.length }]
  }

  const chunks: CodeChunk[] = []

  for (let i = 0; i < lines.length; i += perChunk) {
    const slice = lines.slice(i, i + perChunk)
    chunks.push({ text: slice.join('\n'), lines: slice.length })
  }

  return chunks
}

const PlainCode: FC<{ code: string }> = ({ code }) => {
  const chunks = useMemo(() => chunkByLines(code, CHUNK_LINES), [code])

  if (chunks.length === 1) {
    return <code className="block">{code}</code>
  }

  return (
    <>
      {chunks.map((chunk, index) => (
        <code
          className="block [content-visibility:auto]"
          key={index}
          style={{ containIntrinsicSize: `auto ${chunk.lines * EST_LINE_PX}px` }}
        >
          {chunk.text}
        </code>
      ))}
    </>
  )
}

/** Convert URL references back to literal URLs for code-block clipboard text. */
export function copyableCodeText(code: string): string {
  return code.replace(referenceRe(), (directive, kind: string, value: string) => {
    const url = unquoteReferenceValue(value)

    return kind === 'url' && hasHttpUrlHost(url) ? url : directive
  })
}

export const SyntaxHighlighter: FC<HermesSyntaxHighlighterProps> = ({
  components: { Pre },
  language,
  code,
  defer = false
}) => {
  const { t } = useI18n()
  // Preserve the parser payload for both display and copy, including whitespace.
  const content = code ?? ''

  // Streaming may hand us empty/incomplete fences — render nothing rather
  // than a transient empty card.
  if (!content.trim()) {
    return null
  }

  if (isLikelyProseCodeBlock(language, content)) {
    return <div className="aui-prose-fence whitespace-pre-wrap wrap-anywhere text-foreground">{content}</div>
  }

  const wrap = shouldWrapCodeBlock(language, content)
  const plain = wrap || defer || exceedsHighlightBudget(content)

  return (
    <CodeCard data-streaming={defer ? 'true' : undefined}>
      <CopyButton
        appearance="inline"
        className="absolute right-4 top-1.5 z-10 h-5 gap-0 rounded-md px-1 opacity-0 transition-opacity group-hover/code:opacity-100 focus-visible:opacity-100"
        iconClassName="size-3"
        label={t.assistant.tool.copyCode}
        showLabel={false}
        text={() => copyableCodeText(content)}
      />
      {/* A single width-constrained scroller survives the swap to Shiki. Its
          height follows the code so vertical wheel input reaches the chat. */}
      <CodeCardBody
        className={
          `not-prose select-text px-3 py-2.5 [&_pre]:overflow-visible [&_pre]:p-0 [&_pre]:[white-space:inherit] ${
            wrap
              ? 'whitespace-pre-wrap wrap-anywhere'
              : 'scrollbar-overlay overflow-x-auto whitespace-pre focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring'
          }`
        }
        tabIndex={wrap ? undefined : 0}
      >
        {plain ? (
          <Pre>
            <PlainCode code={content} />
          </Pre>
        ) : (
          <LazyShiki code={content} colorReplacements={SHIKI_COLOR_REPLACEMENTS} language={language || 'text'} />
        )}
      </CodeCardBody>
    </CodeCard>
  )
}
