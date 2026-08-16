'use client'

/**
 * The syntax-highlighted compact diff body, split out of diff-lines.tsx so the
 * highlighter chunk loads lazily on first use instead of on the cold-start
 * path. diff-lines.tsx reaches this through `React.lazy` with a plain
 * `DiffBody` fallback.
 */
import type { CSSProperties } from 'react'
import { Fragment, useMemo } from 'react'

import { type DiffLine, diffLineClass } from '@/components/chat/diff-lines'
import { highlightDualTokens, type ThemedToken } from '@/components/chat/highlight-engine'

/** A token's `htmlStyle` (`font-style: italic`, …) as a React style object. */
function tokenStyle(token: ThemedToken): CSSProperties | undefined {
  if (!token.htmlStyle) {
    return undefined
  }

  return Object.fromEntries(
    Object.entries(token.htmlStyle).map(([property, value]) => [
      property.replace(/-([a-z])/g, (_, letter: string) => letter.toUpperCase()),
      value
    ])
  )
}

export default function SyntaxDiff({
  language,
  lines,
  wrap
}: {
  language: string
  lines: DiffLine[]
  wrap?: boolean
}) {
  const { fg, tokens } = useMemo(
    () => highlightDualTokens(lines.map(line => line.text).join('\n'), language),
    [language, lines]
  )

  return (
    <pre className="shiki" style={{ backgroundColor: 'transparent', color: fg, margin: 0 }}>
      <code>
        {tokens.map((row, index) => (
          <Fragment key={index}>
            {index > 0 && '\n'}
            <span className={diffLineClass(lines[index]?.kind ?? 'context', wrap)}>
              {row.map(token => (
                <span key={token.offset} style={tokenStyle(token)}>
                  {token.content}
                </span>
              ))}
            </span>
          </Fragment>
        ))}
      </code>
    </pre>
  )
}
