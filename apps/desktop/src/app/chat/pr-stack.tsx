import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { openPullRequest } from '@/app/chat/pr-tag'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import type { HermesBranchPullRequest, HermesPrStack, HermesPrStackEntry } from '@/global'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $primaryGatewayGeneration } from '@/store/gateway-primary-route'
import { $prStacks, prStackHasLinks, prStackKey, pullRequestBucket, refreshPrStack } from '@/store/pull-requests'

const STATE_ICON: Record<string, { className: string; icon: string }> = {
  closed: { className: 'text-(--ui-red)', icon: 'git-pull-request-closed' },
  draft: { className: 'text-(--ui-text-quaternary)', icon: 'git-pull-request-draft' },
  merged: { className: 'text-(--ui-purple)', icon: 'git-merge' },
  open: { className: 'text-(--ui-green)', icon: 'git-pull-request' }
}

const SECTION = 'px-2 pt-1.5 pb-1 text-[0.625rem] font-semibold tracking-wider text-(--ui-text-tertiary) uppercase'

/**
 * "Stack 2/3" beside a PR chip whose PR targets another PR's branch (or has PRs built on it).
 * The list reads trunk-first; every row opens that PR on GitHub, so a parent can be inspected
 * without touching the checkout. Edges come from base/head repository + ref, never titles, and
 * an edge with several candidates is shown as ambiguous instead of picked.
 */
export function PrStackChip({ pr, repoPath }: { pr: HermesBranchPullRequest; repoPath: string }) {
  const { t } = useI18n()
  const s = t.statusStack.coding
  const generation = useStore($primaryGatewayGeneration)
  const stack = useStore($prStacks)[prStackKey(repoPath, pr.number)]
  // A retarget or a merged parent shows up first in the PR's own metadata.
  const signature = `${pr.base ?? ''}\u0000${pr.state}`

  // Asked on mount, on window focus and whenever the gateway or the PR's base/state changes, so a
  // failed first ask or a restacked chain is picked up without remounting.
  useEffect(() => {
    if (!pr.stackHint) {
      return
    }

    const refresh = () => void refreshPrStack(repoPath, pr.number, signature)
    refresh()
    window.addEventListener('focus', refresh)

    return () => window.removeEventListener('focus', refresh)
  }, [generation, pr.number, pr.stackHint, repoPath, signature])

  if (!pr.stackHint || !prStackHasLinks(stack)) {
    return null
  }

  const position = stack.chain.findIndex(entry => entry.number === stack.focus) + 1

  return (
    <Popover onOpenChange={open => open && void refreshPrStack(repoPath, pr.number, signature)}>
      <PopoverTrigger asChild>
        <button
          aria-label={s.prStackTitle}
          className="flex shrink-0 items-center gap-0.5 rounded-sm px-1 text-[0.625rem] leading-4 text-muted-foreground/90 tabular-nums hover:bg-(--ui-bg-tertiary) hover:text-foreground"
          data-slot="coding-status-pr-stack"
          type="button"
        >
          <Codicon name="layers" size="0.7rem" />
          {s.prStackPosition(position, stack.chain.length, stack.truncated || Boolean(stack.partial))}
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-96 p-1" side="top">
        <PrStackList stack={stack} />
      </PopoverContent>
    </Popover>
  )
}

export function PrStackList({ stack }: { stack: HermesPrStack }) {
  const { t } = useI18n()
  const s = t.statusStack.coding

  return (
    // One height-capped scroll area for every section: the shared popover does not cap itself.
    <div className="max-h-[min(60vh,28rem)] overflow-y-auto" data-slot="coding-status-pr-stack-list">
      <div className={SECTION}>{s.prStackTitle}</div>
      <div className="flex items-center gap-1 px-2 py-1 text-[0.68rem] text-(--ui-text-tertiary)">
        <Codicon name="git-branch" size="0.7rem" />
        <span className="truncate">{s.prStackBase(stack.root)}</span>
      </div>
      {stack.partial ? (
        <div
          className="flex items-center gap-1 px-2 py-1 text-[0.66rem] text-(--ui-yellow)"
          data-slot="coding-status-pr-stack-partial"
        >
          <Codicon name="warning" size="0.7rem" />
          <span>{s.prStackPartial}</span>
        </div>
      ) : (
        stack.truncated && (
          <div className="px-2 py-1 text-[0.66rem] text-(--ui-text-tertiary)">{s.prStackTruncated}</div>
        )
      )}
      {stack.ambiguousParents.length > 0 && (
        <div data-slot="coding-status-pr-stack-ambiguous">
          <div className="flex items-center gap-1 px-2 pt-1 text-[0.68rem] text-(--ui-yellow)">
            <Codicon name="warning" size="0.7rem" />
            <span className="truncate">{s.prStackAmbiguous(stack.chain[0]?.base ?? stack.root)}</span>
          </div>
          <ul>
            {stack.ambiguousParents.map(entry => (
              <PrStackRow entry={entry} key={entry.number} muted />
            ))}
          </ul>
        </div>
      )}
      <ol>
        {stack.chain.map(entry => (
          <PrStackRow current={entry.number === stack.focus} entry={entry} key={entry.number} />
        ))}
      </ol>
      {stack.children.length > 0 && (
        <>
          <div className={SECTION}>{s.prStackChildren}</div>
          <ul>
            {stack.children.map(entry => (
              <PrStackRow entry={entry} key={entry.number} />
            ))}
          </ul>
        </>
      )}
    </div>
  )
}

function PrStackRow({
  current = false,
  entry,
  muted = false
}: {
  current?: boolean
  entry: HermesPrStackEntry
  muted?: boolean
}) {
  const { t } = useI18n()
  const style = STATE_ICON[pullRequestBucket(entry)] ?? STATE_ICON.open

  return (
    <li>
      <button
        aria-current={current ? 'true' : undefined}
        className={cn(
          'flex w-full min-w-0 flex-col gap-0.5 rounded-md px-2 py-1.5 text-left hover:bg-(--ui-bg-tertiary)',
          current && 'bg-(--ui-bg-secondary)',
          muted && 'opacity-80'
        )}
        data-slot="coding-status-pr-stack-entry"
        onClick={() => openPullRequest(entry)}
        type="button"
      >
        <span className="flex min-w-0 items-center gap-1.5">
          <Codicon className={style.className} name={style.icon} size="0.75rem" />
          <span className="shrink-0 text-xs tabular-nums text-foreground/85">#{entry.number}</span>
          <span className="min-w-0 truncate text-xs text-foreground/85">{entry.title}</span>
          {current && (
            <span className="ml-auto shrink-0 text-[0.625rem] text-(--ui-text-tertiary)">
              {t.statusStack.coding.prStackThis}
            </span>
          )}
        </span>
        <span className="truncate pl-4 text-[0.66rem] text-(--ui-text-tertiary)">
          {entry.branch} → {entry.base}
        </span>
      </button>
    </li>
  )
}
