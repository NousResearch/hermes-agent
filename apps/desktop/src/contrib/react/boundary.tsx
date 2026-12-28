import { createElement, memo, type ReactNode } from 'react'

import { isChunkLoadError } from '@/components/chat/shiki-chunk-boundary'
import { ErrorBoundary } from '@/components/error-boundary'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ErrorState } from '@/components/ui/error-state'
import { Tip } from '@/components/ui/tooltip'

interface ContribBoundaryProps {
  children: ReactNode
  /** Contribution key, shown in the fallback + console tag. */
  id: string
  /** `chip` = inline bar item (tiny fallback); `pane` = zone body. */
  variant?: 'chip' | 'pane'
}

interface ContribRenderProps {
  render: () => ReactNode
}

/** Mount a contribution callback as a component so its hooks and errors belong
 *  to the contribution, not to whichever host surface happened to call it.
 *  Memoized on the callback: registry re-registrations hand over a fresh
 *  `render` when their data changes, so a host re-render (a layout-tree chrome
 *  flip, a sidebar fold) never re-renders the pane's own subtree. */
export const ContribRender = memo(function ContribRender({ render }: ContribRenderProps) {
  return createElement(render)
})

/**
 * The blast wall between a contribution's `render()` and the app. Plugin
 * code throwing during render (bad import, undefined component, logic bug)
 * degrades to a small inline error in ITS slot — the surrounding bar/zone,
 * other plugins, and the app keep working. Every surface that mounts
 * contribution renders wraps them in this.
 *
 * The pane fallback uses the app's canonical `ErrorState` (same icon/title/body
 * as the React boundary and dialog errors) so a crashed contribution reads like
 * every other failure, not a raw stack dump.
 */
export function ContribBoundary({ children, id, variant = 'pane' }: ContribBoundaryProps) {
  return (
    <ErrorBoundary
      fallback={({ error, reset }) => {
        // A rejected `React.lazy` import stays rejected: only a page reload can fetch it again.
        const retry = isChunkLoadError(error) ? () => window.location.reload() : reset

        return variant === 'chip' ? (
          <Tip label={`${id}: ${error.message}`}>
            <button
              className="inline-flex items-center gap-1 rounded px-1.5 text-[0.6875rem] text-destructive transition-colors hover:bg-(--chrome-action-hover)"
              onClick={retry}
              type="button"
            >
              <Codicon name="warning" size="0.7rem" />
              {id}
            </button>
          </Tip>
        ) : (
          <div className="grid h-full place-items-center p-6">
            <ErrorState description={error.message} title={`“${id}” failed to render`}>
              <Button className="justify-self-center" onClick={retry} size="sm" variant="outline">
                <Codicon name="refresh" size="0.8rem" />
                Retry
              </Button>
            </ErrorState>
          </div>
        )
      }}
      label={`contrib:${id}`}
    >
      {children}
    </ErrorBoundary>
  )
}
