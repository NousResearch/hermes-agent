import type { ReactElement } from 'react'

import { StatusSection } from '@/components/chat/status-section'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import type { DesktopRouteTaskInput, DesktopTaskProgress } from '@/global'
import { cn } from '@/lib/utils'
import { cancelTask, queueTask, useTaskRoute } from '@/store/task-router'

/** Reconstructed from the last progress so the two tier-3 actions can act on
 *  the exact task that failed to route. */
function inputFor(progress: DesktopTaskProgress): DesktopRouteTaskInput {
  return {
    taskId: progress.taskId,
    conversationId: progress.conversationId ?? '',
    text: ''
  }
}

const STATE_LABEL: Record<DesktopTaskProgress['state'], string> = {
  queued: 'Queued',
  dispatching: 'Sending…',
  running: 'Running elsewhere',
  succeeded: 'Done',
  failed: 'Couldn’t run',
  cancelled: 'Cancelled'
}

function ProgressRow({ progress }: { progress: DesktopTaskProgress }): ReactElement {
  const live = progress.state === 'queued' || progress.state === 'dispatching' || progress.state === 'running'
  return (
    <div className="flex items-center gap-2 px-2 py-1 text-xs" data-slot="task-route-progress">
      {live ? (
        <GlyphSpinner ariaLabel={STATE_LABEL[progress.state]} className="text-muted-foreground/80" spinner="braille" />
      ) : (
        <Codicon
          className={cn(
            'shrink-0',
            progress.state === 'failed' ? 'text-destructive/80' : 'text-muted-foreground/70'
          )}
          name={progress.state === 'succeeded' ? 'check' : progress.state === 'failed' ? 'error' : 'circle-slash'}
          size="0.8rem"
        />
      )}
      <span className="min-w-0 truncate text-muted-foreground/92">{STATE_LABEL[progress.state]}</span>
      {progress.detail && <span className="min-w-0 truncate text-muted-foreground/70">{progress.detail}</span>}
    </div>
  )
}

/**
 * OPEN-VERSE v2.0.6 / v2.1.0 — the Task Router's face in the Task view.
 *
 * Tier 3 renders the spec's message VERBATIM with exactly the two actions the
 * spec names — `Queue Task` and `Cancel`. Nothing is reworded, nothing else is
 * offered, and a task that could not be routed never shows a running state.
 * Tier 1 and tier 2 show honest progress instead (running here / running on
 * another computer), so the same card covers all three tiers.
 *
 * Renders nothing when the conversation has no routed task, so the status
 * stack drops the section entirely.
 */
export function TaskRouteCard({ conversationId }: { conversationId: null | string }): ReactElement | null {
  const { decision, progress } = useTaskRoute(conversationId)

  if (!decision && progress.length === 0) return null

  const actionable = progress.filter(
    item => item.state === 'queued' || item.state === 'dispatching' || item.state === 'failed'
  )
  const latest = actionable[0] ?? progress[0]

  return (
    <StatusSection
      icon={<Codicon className="text-muted-foreground/70" name="server-process" size="0.8rem" />}
      label="Task routing"
    >
      {decision && latest ? (
        <div className="px-2 py-1.5" data-slot="task-route-unavailable">
          {/* The spec's copy, unchanged: this string is the contract. */}
          <p className="text-xs text-muted-foreground/92">{decision.message}</p>
          <div className="mt-1.5 flex items-center gap-1">
            {decision.actions.map(action =>
              action.id === 'queue' ? (
                <Button
                  key={action.id}
                  onClick={() => void queueTask(inputFor(latest))}
                  size="xs"
                  variant="secondary"
                >
                  {action.label}
                </Button>
              ) : (
                <Button
                  key={action.id}
                  onClick={() => void cancelTask(inputFor(latest))}
                  size="xs"
                  variant="text"
                >
                  {action.label}
                </Button>
              )
            )}
          </div>
        </div>
      ) : null}
      {progress.map(item => (
        <ProgressRow key={item.taskId} progress={item} />
      ))}
    </StatusSection>
  )
}
