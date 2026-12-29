import type { ThemedToken, TokensResult } from '@pierre/highlights'
import { type CSSProperties, type ReactNode, useEffect, useMemo, useState } from 'react'

import { chunkTextLines, type TextLineChunk } from '@/components/chat/fixed-row-window'
import { useMeasuredChunkWindow } from '@/components/chat/measured-chunk-window'
import type { HighlightTheme } from '@/components/chat/shiki-config'

import { usePreviewSelectAll } from './preview-select-all'

const CHUNK_LINES = 200

const rowText = (row: string) => row

export interface SourceBodyProps {
  language: string
  renderGutterCell: (line: number) => ReactNode
  text: string
  theme: HighlightTheme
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
      <div className="grid grid-cols-[auto_minmax(0,1fr)]" key={row}>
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
  const chunks = useMemo(() => chunkTextLines(text, CHUNK_LINES), [text])
  const findRows = useMemo(() => chunks.flatMap(chunk => chunk.lines), [chunks])

  const { items, measureRef, scrollerRef, totalPx } = useMeasuredChunkWindow({
    chunkRows: CHUNK_LINES,
    chunks,
    findRows,
    overscan: 1,
    rowAttr: 'data-find-row-start',
    rowText
  })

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
      <div className="relative font-mono text-[0.7rem]" style={{ height: totalPx }}>
        {items.map(item => (
          <div
            className="absolute inset-x-0"
            data-index={item.index}
            key={item.key}
            ref={measureRef}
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
