'use client'

import { type ComponentType, lazy, type LazyExoticComponent, type ReactNode, Suspense } from 'react'

import { ExplainerPlaceholder } from './explainer-placeholder'
import { RichBoundary } from './rich-boundary'
import type { RichFenceProps } from './types'

// Root renderer for fenced code blocks: a language → lazy-renderer table. Each
// renderer is split and loaded only when a block of that language appears. The
// Mermaid renderer defers its heavier runtime import until after its source
// fallback has had a chance to paint.
const LAZY_FENCE: Record<string, LazyExoticComponent<ComponentType<RichFenceProps>>> = {
  explainer: lazy(() => import('./explainer-embed')),
  listing: lazy(() => import('./listing-embed')),
  mermaid: lazy(() => import('./mermaid-embed')),
  svg: lazy(() => import('./svg-embed'))
}

export const RICH_FENCE_LANGUAGES: ReadonlySet<string> = new Set(Object.keys(LAZY_FENCE))

/** What a fence shows when its renderer cannot (yet): streaming, chunk load,
 *  parse failure, or preview-only text. Most languages show their source; an
 *  ```explainer never does, because only its parsed spec is credential-masked
 *  and a raw or half-streamed fence can hold a secret in clear. */
export function richFenceSourceFallback({
  code,
  fallback,
  language,
  streaming
}: RichFenceProps & { fallback: ReactNode; language?: string }): ReactNode {
  return language?.toLowerCase() === 'explainer' ? <ExplainerPlaceholder code={code} streaming={streaming} /> : fallback
}

interface RichCodeBlockProps extends RichFenceProps {
  /** Rendered for unhandled languages, while the chunk loads, and on failure
   *  (typically the normal syntax-highlighted code block). */
  fallback: ReactNode
  language?: string
}

export function RichCodeBlock({ code, fallback: sourceFallback, language, streaming }: RichCodeBlockProps) {
  const Renderer = language ? LAZY_FENCE[language.toLowerCase()] : undefined

  if (!Renderer) {
    return <>{sourceFallback}</>
  }

  const fallback = richFenceSourceFallback({ code, fallback: sourceFallback, language, streaming })

  return (
    <RichBoundary fallback={fallback} resetKey={code} streaming={streaming}>
      <Suspense fallback={fallback}>
        <Renderer code={code} streaming={streaming} />
      </Suspense>
    </RichBoundary>
  )
}
