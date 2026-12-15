import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import type { HermesHandoffBlocker, HermesHandoffPreview } from '@/global'
import { useI18n } from '@/i18n'
import type { WorktreeHandoffCopy } from '@/i18n/types_worktree_handoff'
import { desktopGit } from '@/lib/desktop-git'
import { pathLeaf } from '@/lib/display-path'
import { notify } from '@/store/notifications'
import { $handoffRequest, chatBusyIn, closeHandoff, previewHandoff, runHandoff } from '@/store/worktree-handoff'

const LISTED_CHANGES = 8

// Git's own names for the operation a marker file means; shown as-is.
const OPERATION_BY_MARKER: Record<string, string> = {
  BISECT_LOG: 'bisect',
  CHERRY_PICK_HEAD: 'cherry-pick',
  MERGE_HEAD: 'merge',
  REVERT_HEAD: 'revert',
  'rebase-apply': 'rebase',
  'rebase-merge': 'rebase'
}

interface Names {
  from: string
  to: string
}

type BlockerCopy = (blocker: HermesHandoffBlocker, copy: WorktreeHandoffCopy, names: Names) => string

const where = (side: 'destination' | 'source', names: Names) => (side === 'source' ? names.from : names.to)

const BLOCKER_COPY: Record<HermesHandoffBlocker['code'], BlockerCopy> = {
  'destination-dirty': (blocker, copy, names) => {
    const overlapping = 'overlapping' in blocker ? blocker.overlapping : []
    const base = copy.blockDestinationDirty(names.to)

    return overlapping.length ? `${base} ${copy.blockOverlap(overlapping.join(', '))}` : base
  },
  'different-repo': (_blocker, copy) => copy.blockDifferentRepo,
  locked: (blocker, copy, names) => copy.blockLocked('side' in blocker ? where(blocker.side, names) : names.to),
  'no-commit': (_blocker, copy) => copy.blockNoCommit,
  'operation-in-progress': (blocker, copy, names) =>
    'side' in blocker
      ? copy.blockOperation(where(blocker.side, names), OPERATION_BY_MARKER[blocker.detail] ?? blocker.detail)
      : '',
  'same-checkout': (_blocker, copy) => copy.blockSameCheckout
}

async function busyChatAround(from: string, to: string): Promise<boolean> {
  const trees = await desktopGit()
    ?.worktreeList(to)
    .catch(() => [])

  return chatBusyIn([from, to], [from, to, ...(trees ?? []).map(tree => tree.path)])
}

/**
 * Preview and confirm a hand-off of a chat's work between a worktree and the
 * main checkout. Mounted once beside the new-worktree dialog; `$handoffRequest`
 * opens it. It shows what moves (branch, commits ahead, each changed file)
 * and every reason git would refuse, before anything changes.
 */
export function WorktreeHandoffDialog() {
  const { t } = useI18n()
  const copy = t.sidebar.projects.handoff
  const request = useStore($handoffRequest)
  const [preview, setPreview] = useState<HermesHandoffPreview | null>(null)
  const [busyChat, setBusyChat] = useState(false)
  const [loadError, setLoadError] = useState('')
  const [pending, setPending] = useState(false)

  useEffect(() => {
    let live = true
    setPreview(null)
    setLoadError('')
    setBusyChat(false)

    if (request) {
      void Promise.all([previewHandoff(request.from, request.to), busyChatAround(request.from, request.to)]).then(
        ([next, busy]) => live && (setPreview(next), setBusyChat(busy)),
        err => live && setLoadError(err instanceof Error ? err.message : String(err))
      )
    }

    return () => {
      live = false
    }
  }, [request])

  if (!request) {
    return null
  }

  const names = { from: pathLeaf(request.from), to: pathLeaf(request.to) }
  const blockers = (preview?.blockers ?? []).map(blocker => BLOCKER_COPY[blocker.code](blocker, copy, names))
  const reasons = busyChat ? [...blockers, copy.blockBusyChat] : blockers
  const changes = preview?.changes ?? []
  const branch = preview?.from.branch ?? copy.thisCommit

  const move = async () => {
    setPending(true)

    try {
      const outcome = await runHandoff(request)

      if (outcome.ok) {
        closeHandoff()
      } else if (outcome.code === 'blocked' && outcome.preview) {
        setPreview(outcome.preview)
      } else {
        const failed = outcome.code === 'unwind-failed'
        notify({
          kind: failed ? 'error' : 'warning',
          message: failed
            ? copy.unwindFailedBody(outcome.recoveryRef ?? '', request.from)
            : copy.unwoundBody(outcome.message),
          persistent: failed,
          title: failed ? copy.unwindFailedTitle : copy.unwoundTitle
        })
        closeHandoff()
      }
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : String(err))
    } finally {
      setPending(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && !pending && closeHandoff()} open>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{request.backName ? copy.moveBack(request.backName) : copy.titleToMain}</DialogTitle>
          <DialogDescription>{copy.description(branch, names.to)}</DialogDescription>
        </DialogHeader>

        {!preview && !loadError && <p className="text-sm text-(--ui-text-secondary)">{copy.checking}</p>}

        {loadError && (
          <p className="text-sm text-destructive" role="alert">
            {copy.checkFailed}: {loadError}
          </p>
        )}

        {preview && (
          <div className="grid gap-2 text-sm" data-testid="handoff-preview">
            <div className="flex items-center gap-1.5">
              <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="git-branch" size="0.8rem" />
              <span className="truncate font-medium">{branch}</span>
              {preview.ahead > 0 && (
                <span className="shrink-0 text-xs text-(--ui-text-tertiary)">{copy.ahead(preview.ahead)}</span>
              )}
            </div>

            <div className="text-(--ui-text-secondary)">
              {changes.length ? copy.changes(changes.length) : copy.noChanges}
            </div>

            {changes.length > 0 && (
              <ul className="grid gap-0.5 rounded-md border border-(--ui-stroke-tertiary) px-2 py-1.5 font-mono text-xs">
                {changes.slice(0, LISTED_CHANGES).map(change => (
                  <li className="flex min-w-0 gap-2" key={change.path}>
                    <span className="w-16 shrink-0 text-(--ui-text-tertiary)">{copy.status[change.status]}</span>
                    <span className="truncate">{change.path}</span>
                  </li>
                ))}
                {changes.length > LISTED_CHANGES && (
                  <li className="text-(--ui-text-tertiary)">{copy.more(changes.length - LISTED_CHANGES)}</li>
                )}
              </ul>
            )}

            <p className="text-xs text-(--ui-text-tertiary)">
              {changes.some(change => change.staged) ? `${copy.stagedKept} ` : ''}
              {copy.ignoredStay}
            </p>

            {reasons.length > 0 && (
              <ul
                className="grid gap-1 rounded-md border border-destructive/40 bg-destructive/5 px-2 py-1.5 text-xs"
                data-testid="handoff-blockers"
                role="alert"
              >
                {reasons.map(reason => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        <DialogFooter>
          <Button disabled={pending} onClick={closeHandoff} type="button" variant="ghost">
            {t.common.cancel}
          </Button>
          <Button disabled={pending || !preview || reasons.length > 0} onClick={() => void move()} type="button">
            {pending ? copy.moving : copy.move}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
