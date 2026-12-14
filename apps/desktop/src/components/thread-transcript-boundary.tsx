import { type ReactNode } from 'react'

import { ErrorBoundary } from '@/components/error-boundary'
import { ThreadTranscriptErrorFallback } from '@/components/thread-transcript-error-fallback'

/** The transcript, wrapped in a boundary of its own.
 *
 *  A DOM race that hits the transcript used to reach the root boundary,
 *  whose fallback replaces the whole window — so the user saw the
 *  full-screen "the interface broke" page flash over the entire app before
 *  the automatic recovery re-rendered it.
 *
 *  React cannot re-render the children that threw (the same subtree throws
 *  again and the error escapes the boundary), so a boundary that replaces
 *  its subtree cannot keep the previous view on screen. What this boundary
 *  changes is the blast radius: the transcript is replaced, and everything
 *  around it — the sidebar, the composer, the rest of the interface —
 *  stays. The fallback is a quiet notice in the transcript's own space
 *  rather than a full-screen page.
 */
export function ThreadTranscriptBoundary({ children }: { children: ReactNode }) {
  return (
    <ErrorBoundary
      fallback={({ error, reset, componentStack }) => (
        <ThreadTranscriptErrorFallback componentStack={componentStack} error={error} reset={reset} />
      )}
      label="chat:transcript"
    >
      {children}
    </ErrorBoundary>
  )
}
