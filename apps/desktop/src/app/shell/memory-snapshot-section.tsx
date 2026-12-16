import type { MemorySnapshotScope, MemorySnapshotSide } from '@hermes/shared'
import { useContext, useEffect } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import type { MemorySnapshotState } from './hooks/use-memory-snapshot'
import { StatusbarMenuCloseContext } from './statusbar-controls'

interface MemorySnapshotSectionProps {
  /** Opens a new chat through the app's own new-chat path. Receives the chat the receipt describes
   *  so the caller can refuse when focus moved; never carries or resends anything typed here. */
  onStartFresh: (sessionId: string) => void
  state: MemorySnapshotState
}

type Copy = ReturnType<typeof useI18n>['t']['shell']['statusbar']['contextUsagePanel']['memory']

/** `unknown` (no stored prompt to read) and `none` (no memory block) are different answers: the
 *  first is "we cannot tell", the second is "this chat loaded no memory". */
function sideText(side: MemorySnapshotSide, copy: Copy): string {
  if (side.loaded === 'unknown') {
    return copy.unknown
  }

  return side.loaded === 'none' ? copy.none : copy.entries(side.entries ?? 0)
}

/** The chat's memory receipt beside its context: which agent notes and user profile its prompt
 *  carries against what a new chat would load now. Counts only, never memory text. Hidden against a
 *  gateway that predates the receipt. Mounts with the popover, so each opening re-reads memory on
 *  disk (it can change while the chat sits idle). */
export function MemorySnapshotSection({ onStartFresh, state }: MemorySnapshotSectionProps) {
  const { t } = useI18n()
  const closeMenu = useContext(StatusbarMenuCloseContext)
  const copy = t.shell.statusbar.contextUsagePanel.memory
  const { refresh, sessionId, snapshot, status } = state

  useEffect(() => {
    refresh?.()
  }, [refresh])

  if (status === 'idle' || status === 'unsupported' || !sessionId) {
    return null
  }

  const scopeLabel = (scope: MemorySnapshotScope['scope']) => (scope === 'user' ? copy.profile : copy.notes)

  return (
    <div className="flex flex-col gap-1.5 border-t border-(--ui-stroke-tertiary) pt-2" data-slot="context-memory-snapshot">
      <p className="font-medium text-foreground">{copy.title}</p>

      {!snapshot ? (
        <p className="text-[0.6875rem] text-muted-foreground">{status === 'error' ? copy.unavailable : copy.loading}</p>
      ) : (
        <>
          <ul className="flex flex-col gap-1">
            {snapshot.scopes.map(scope => (
              <li
                className="flex items-center justify-between gap-2"
                data-status={scope.status}
                data-testid={`memory-snapshot-${scope.scope}`}
                key={scope.scope}
              >
                <span className="truncate text-muted-foreground">{scopeLabel(scope.scope)}</span>

                <span
                  className={cn(
                    'shrink-0 tabular-nums',
                    scope.status === 'changed' ? 'text-primary' : 'text-foreground',
                    scope.status === 'unknown' && 'text-muted-foreground'
                  )}
                >
                  {sideText(scope.chat, copy)}
                  {scope.status === 'changed' && (
                    <span className="text-muted-foreground"> · {copy.now(sideText(scope.current, copy))}</span>
                  )}
                </span>
              </li>
            ))}
          </ul>

          {snapshot.state === 'unknown' && (
            <p className="text-[0.6875rem] text-muted-foreground">{copy.unknownHint}</p>
          )}

          {snapshot.state === 'known' && snapshot.fresh_chat_recommended && (
            <>
              <p className="text-[0.6875rem] text-muted-foreground">{copy.staleHint}</p>
              <Button
                className="w-full justify-start"
                onClick={() => {
                  closeMenu()
                  onStartFresh(sessionId)
                }}
                size="xs"
                type="button"
                variant="ghost"
              >
                <Codicon name="add" size="0.75rem" />
                {copy.freshChat}
              </Button>
            </>
          )}
        </>
      )}
    </div>
  )
}
