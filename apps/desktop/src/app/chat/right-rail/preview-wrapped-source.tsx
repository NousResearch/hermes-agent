import type { ThemedToken, TokensResult } from '@pierre/highlights'
import { defaultRangeExtractor, observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import { type CSSProperties, type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

import { chunkTextLines, type TextLineChunk } from '@/components/chat/fixed-row-window'
import { exceedsHighlightBudget, type HighlightTheme } from '@/components/chat/shiki-config'
import { registerFindVirtualSource } from '@/lib/find-virtual-source'

import { usePreviewSelectAll } from './preview-select-all'

const CHUNK_LINES = 200
const LINE_PX = 20
// Only sizes chunks that have not been on screen yet; mounted ones are measured.
const ESTIMATED_COLUMNS = 90
const UNMEASURED_PANE = { height: 800, width: 600 }

export interface SourceBodyProps {
  language: string
  renderGutterCell: (line: number) => ReactNode
  text: string
  theme: HighlightTheme
}

function estimateChunkPx(chunk: TextLineChunk): number {
  return chunk.lines.reduce((px, line) => px + Math.max(1, Math.ceil(line.length / ESTIMATED_COLUMNS)) * LINE_PX, 0)
}

/** Tokens name their CSS properties the CSS way (`font-style`). */
function tokenStyle({ htmlStyle }: ThemedToken): CSSProperties {
  return Object.fromEntries(
    Object.entries(htmlStyle ?? {}).map(([name, value]) => [name.replace(/-(.)/g, (_, c: string) => c.toUpperCase()), value])
  )
}

function useHighlight(code: string, language: string, theme: HighlightTheme): null | TokensResult {
  const [done, setDone] = useState<{ code: string; language: string; result: TokensResult }>()

  useEffect(() => {
    if (exceedsHighlightBudget(code)) {
      return
    }

    let cancelled = false

    // Dynamic import keeps the highlighter off the cold-start path. Without it
    // the rows stay plain, which is the same layout.
    void import('@/components/chat/highlight-engine')
      .then(({ highlightDualTokens }) => {
        if (!cancelled) {
          setDone({ code, language, result: highlightDualTokens(code, language, theme) })
        }
      })
      .catch(() => undefined)

    return () => {
      cancelled = true
    }
  }, [code, language, theme])

  return done?.code === code && done.language === language ? done.result : null
}

function WrappedChunk({
  chunk,
  language,
  renderGutterCell,
  theme
}: Omit<SourceBodyProps, 'text'> & { chunk: TextLineChunk }) {
  const highlight = useHighlight(chunk.text, language, theme)

  return chunk.lines.map((line, offset) => {
    const row = chunk.start + offset

    return (
      // The whole row, not only its number: a long paragraph is still being read when its number has scrolled out.
      <div className="grid grid-cols-[auto_minmax(0,1fr)]" data-source-line={row + 1} key={row}>
        <div className="select-none text-right text-muted-foreground/55">{renderGutterCell(row + 1)}</div>
        <div className="preview-source-code min-w-0" data-find-row-start={row} data-selectable-text="true">
          {/* Same wrapping rules as CodeMirror's lineWrapping, so Edit never reflows the file. */}
          <pre
            className="shiki min-h-5 whitespace-break-spaces px-2.5 font-mono leading-5 wrap-anywhere"
            style={{ color: highlight?.fg }}
          >
            {highlight?.tokens[offset]?.length
              ? highlight.tokens[offset].map((token, index) => (
                  <span key={index} style={tokenStyle(token)}>
                    {token.content}
                  </span>
                ))
              : line || '\n'}
          </pre>
        </div>
      </div>
    )
  })
}

/** Prose: long lines wrap, so row heights vary. Whole chunks are windowed and
 *  measured, unlike the fixed-height rows code uses. */
export function WrappedSource({ language, renderGutterCell, text, theme }: SourceBodyProps) {
  const { ref: selectAllRef, ...selectAllProps } = usePreviewSelectAll(text)
  const scrollerRef = useRef<HTMLDivElement | null>(null)
  const chunks = useMemo(() => chunkTextLines(text, CHUNK_LINES), [text])
  const findRows = useMemo(() => chunks.flatMap(chunk => chunk.lines), [chunks])
  // Find-in-page needs its target row mounted before the scroll reaches it.
  const [revealed, setRevealed] = useState(0)

  const virtualizer = useVirtualizer({
    count: chunks.length,
    estimateSize: index => estimateChunkPx(chunks[index]!),
    getScrollElement: () => scrollerRef.current,
    initialRect: UNMEASURED_PANE,
    measureElement: element =>
      (element as HTMLElement).offsetHeight || estimateChunkPx(chunks[Number((element as HTMLElement).dataset.index)]!),
    // A pane with no layout yet still renders its first rows.
    observeElementRect: (instance, onRect) =>
      observeElementRect(instance, rect => onRect(rect.height ? rect : UNMEASURED_PANE)),
    overscan: 1,
    rangeExtractor: range =>
      [...new Set([...defaultRangeExtractor(range), Math.min(revealed, chunks.length - 1)])].sort((a, b) => a - b)
  })

  useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node) {
      return
    }

    return registerFindVirtualSource(node, {
      revealRow: row => {
        flushSync(() => setRevealed(Math.floor(row / CHUNK_LINES)))
        node.querySelector(`[data-find-row-start="${row}"]`)?.scrollIntoView?.({ block: 'nearest' })
      },
      rows: findRows
    })
  }, [findRows])

  return (
    <div
      className="h-full overflow-x-hidden overflow-y-auto"
      data-copy-as-text=""
      ref={node => {
        scrollerRef.current = node

        return selectAllRef(node)
      }}
      {...selectAllProps}
    >
      <div className="relative font-mono text-[0.7rem]" style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map(item => (
          <div
            className="absolute inset-x-0"
            data-index={item.index}
            key={item.key}
            ref={virtualizer.measureElement}
            style={{ top: item.start }}
          >
            <WrappedChunk
              chunk={chunks[item.index]!}
              language={language}
              renderGutterCell={renderGutterCell}
              theme={theme}
            />
          </div>
        ))}
      </div>
    </div>
  )
}
