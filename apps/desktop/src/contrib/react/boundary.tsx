import { createElement, memo, type ReactNode } from 'react'

import { ErrorBoundary, recoverFromChunkError } from '@/components/error-boundary'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ErrorState } from '@/components/ui/error-state'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isChunkLoadError } from '@/lib/chunk-load-error'

interface ContribBoundaryProps {
  children: ReactNode
  /** Contribution key, shown in the fallback + console tag. */
  id: string
  /** `chip` = inline bar item (tiny fallback); `pane` = zone body. */
  variant?: 'chip' | 'pane'
}

interface ContribRenderProps {
  render: (props: { onClose?: () => void }) => ReactNode
  /** Route hosts supply their own return/close action; other surfaces omit it. */
  onClose?: () => void
}

/** Mount a contribution callback as a component so its hooks and errors belong
 *  to the contribution, not to whichever host surface happened to call it.
 *  Registry re-registrations hand over a fresh `render` when data changes.
 *  A host-only render can leave the contribution's own subtree alone. */
export const ContribRender = memo(function ContribRender({ render, onClose }: ContribRenderProps) {
  return createElement(render, { onClose })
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
 *
 * A part of the app that did not load (a Webapp tab open across an upgrade)
 * reloads into the newer build when that interrupts nothing; until then the
 * action is a reload, since a rejected `React.lazy` import stays rejected.
 */
export function ContribBoundary({ children, id, variant = 'pane' }: ContribBoundaryProps) {
  const { t } = useI18n()

  return (
    <ErrorBoundary
      fallback={({ error, reset }) => {
        const missingChunk = isChunkLoadError(error)
        const retry = missingChunk ? () => window.location.reload() : reset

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
                {missingChunk ? t.errors.reloadWindow : 'Retry'}
              </Button>
            </ErrorState>
          </div>
        )
      }}
      label={`contrib:${id}`}
      onError={recoverFromChunkError}
    >
      {children}
    </ErrorBoundary>
  )
}
