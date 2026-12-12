'use client'

/**
 * The lazy code-block highlighter. Every consumer reaches this module through
 * `React.lazy(() => import('./shiki-block'))` — see `LazyShiki` in
 * shiki-highlighter.tsx — so the highlighter (highlight-engine.ts and its
 * WebAssembly lexer) stays off the cold-start path and loads on the first
 * highlighted code block instead.
 *
 * Do NOT import this module statically from anything the entry graph
 * reaches, or the chunk moves back into boot.
 *
 * Highlighted output is stored in a module-level LRU cache keyed by (scope,
 * language, code), so a REMOUNT of an unchanged code block (the
 * warm-session-switch path of #95595) paints the cached HTML synchronously
 * and never re-tokenizes. Misses are debounced so a streaming block settles
 * before the work starts.
 */
import { useEffect, useMemo, useState } from 'react'

import { highlightToHtml } from '@/components/chat/highlight-engine'
import { highlightScope, type HighlightTheme, SHIKI_THEME } from '@/components/chat/shiki-config'
import { highlightCache, highlightCacheKey } from '@/components/chat/shiki-highlight-cache'

import { PlainShiki } from './shiki-plain'

/** Debounce before a cache miss is highlighted, so streaming blocks settle first. */
const HIGHLIGHT_DELAY_MS = 120

export interface CachedShikiBlockProps {
  language: string
  code: string
  /** Theme override; defaults to the shared SHIKI_THEME. */
  theme?: HighlightTheme
}

interface Highlighted {
  key: string
  html: string
}

function cachedHighlight(key: string): Highlighted | null {
  const html = highlightCache.get(key)

  return html === undefined ? null : { key, html }
}

export default function CachedShikiBlock({ language, code, theme = SHIKI_THEME }: CachedShikiBlockProps) {
  const cacheKey = useMemo(() => highlightCacheKey(highlightScope(theme), language, code), [language, code, theme])

  const [highlighted, setHighlighted] = useState<Highlighted | null>(() => cachedHighlight(cacheKey))

  // Paint HTML only under the key it was made for. New props re-render this
  // same instance, and a cache miss keeps the old state through the debounce:
  // painting it would show the previous code (or theme) in this block.
  const html = highlighted?.key === cacheKey ? highlighted.html : (highlightCache.get(cacheKey) ?? null)

  useEffect(() => {
    // Cache hit — no highlighter work at all. This is the warm-switch path:
    // the previous visit already rendered this block, so paint it again.
    const cached = cachedHighlight(cacheKey)

    if (cached) {
      setHighlighted(cached)

      return
    }

    const timer = window.setTimeout(() => {
      try {
        const result = highlightToHtml(language, code, theme)

        highlightCache.set(cacheKey, result)
        setHighlighted({ key: cacheKey, html: result })
      } catch (error) {
        // Never let a highlight failure blank a block: keep the plain render.
        console.error('code highlight failed; rendering plain code', error)
      }
    }, HIGHLIGHT_DELAY_MS)

    return () => window.clearTimeout(timer)
  }, [cacheKey, code, language, theme])

  if (html === null) {
    // Keep the same pre/code geometry during the debounce. An empty render
    // collapses every cold code card, then shifts the transcript when color
    // arrives. React escapes the payload; only highlighting uses cached HTML.
    return <PlainShiki code={code} />
  }

  return <div className="rs-root not-prose" dangerouslySetInnerHTML={{ __html: html }} data-testid="shiki-container" />
}
