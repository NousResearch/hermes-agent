import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { displayPath } from '@/lib/display-path'
import { cn } from '@/lib/utils'
import {
  $reviewDetectedRepos,
  $reviewFallbackMode,
  $reviewIsRepo,
  $reviewScopeCwd,
  resetReviewScopeToSession,
  switchReviewRepo
} from '@/store/review'
import { repoDisplayLabel, sameRepoPath } from '@/store/review-helpers'
import { $currentCwd } from '@/store/session'

function uniqueRepos(repos: readonly string[], active: null | string): string[] {
  const out: string[] = []

  const add = (candidate: null | string) => {
    const trimmed = candidate?.trim()

    if (trimmed && !out.some(existing => sameRepoPath(existing, trimmed))) {
      out.push(trimmed)
    }
  }

  for (const repo of repos) {
    add(repo)
  }

  add(active)

  return out
}

/**
 * Compact context strip under the Review header showing which repository or
 * worktree is currently diffed, a dropdown to switch between detected repos
 * when a turn touched multiple repositories, and a one-click return control
 * whenever the pane is pinned away from the session's `cwd`.
 */
export function ReviewRepoBar() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const scopeCwd = useStore($reviewScopeCwd)
  const currentCwd = useStore($currentCwd)
  const detectedRepos = useStore($reviewDetectedRepos)
  const isRepo = useStore($reviewIsRepo)
  const fallbackMode = useStore($reviewFallbackMode)

  const activeRepo = scopeCwd?.trim() || currentCwd?.trim() || null
  const isPinnedAway = Boolean(scopeCwd?.trim() && !sameRepoPath(scopeCwd, currentCwd))
  const switcherRepos = uniqueRepos(detectedRepos, isRepo ? activeRepo : null)
  const canSwitchRepos = switcherRepos.length > 1 || (isPinnedAway && Boolean(currentCwd?.trim()))

  if (!isRepo) {
    if (!fallbackMode) {
      return null
    }

    return (
      <div
        className="flex shrink-0 items-center gap-1.5 px-2.5 pb-1.5 text-[0.66rem] text-(--ui-text-secondary)"
        data-slot="review-repo-bar"
        data-suppress-pane-reveal-side=""
      >
        <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="diff" size="0.75rem" />
        <span className="min-w-0 flex-1 truncate" data-slot="review-turn-fallback-badge">
          {c.turnDiffLabel}
        </span>
        {detectedRepos.length > 0 && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <button
                aria-label={c.switchRepo}
                className="flex shrink-0 cursor-pointer items-center gap-1 rounded px-1 py-0.5 text-[0.64rem] text-(--ui-text-tertiary) transition-colors hover:bg-(--ui-row-hover-background) hover:text-foreground"
                type="button"
              >
                <Codicon name="repo" size="0.7rem" />
                <Codicon name="chevron-down" size="0.65rem" />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-56" sideOffset={4}>
              {detectedRepos.map(repo => (
                <DropdownMenuItem key={repo} onSelect={() => void switchReviewRepo(repo)}>
                  <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="repo" size="0.75rem" />
                  <span className="min-w-0 flex-1 truncate" title={displayPath(repo)}>
                    {repoDisplayLabel(repo, detectedRepos)}
                  </span>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        )}
      </div>
    )
  }

  if (!activeRepo) {
    return null
  }

  const label = repoDisplayLabel(activeRepo, switcherRepos)

  return (
    <div
      className="flex shrink-0 items-center gap-1 px-2.5 pb-1 text-[0.66rem] text-(--ui-text-secondary)"
      data-slot="review-repo-bar"
      data-suppress-pane-reveal-side=""
    >
      {canSwitchRepos ? (
        <DropdownMenu>
          <Tip label={displayPath(activeRepo)}>
            <DropdownMenuTrigger asChild>
              <button
                aria-label={`${c.switchRepo}: ${label}`}
                className="flex min-w-0 flex-1 cursor-pointer items-center gap-1 rounded px-1 py-0.5 text-left transition-colors hover:bg-(--ui-row-hover-background) hover:text-foreground"
                type="button"
              >
                <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="repo" size="0.75rem" />
                <span className="min-w-0 flex-1 truncate font-medium">{label}</span>
                <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="chevron-down" size="0.68rem" />
              </button>
            </DropdownMenuTrigger>
          </Tip>
          <DropdownMenuContent align="start" className="w-60" sideOffset={4}>
            {switcherRepos.map(repo => {
              const active = sameRepoPath(repo, activeRepo)

              return (
                <DropdownMenuItem
                  className={cn(active && 'text-foreground')}
                  key={repo}
                  onSelect={() => void switchReviewRepo(repo)}
                >
                  <Codicon
                    className={cn('shrink-0', active ? 'text-foreground' : 'text-(--ui-text-tertiary)')}
                    name={active ? 'check' : 'repo'}
                    size="0.75rem"
                  />
                  <div className="flex min-w-0 flex-1 flex-col">
                    <span className="truncate font-medium">{repoDisplayLabel(repo, switcherRepos)}</span>
                    <span className="truncate font-mono text-[0.6rem] text-(--ui-text-tertiary)">
                      {displayPath(repo)}
                    </span>
                  </div>
                </DropdownMenuItem>
              )
            })}
            {isPinnedAway && currentCwd?.trim() && (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem onSelect={resetReviewScopeToSession}>
                  <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="arrow-left" size="0.75rem" />
                  <div className="flex min-w-0 flex-1 flex-col">
                    <span className="truncate">{c.returnToChatFolder}</span>
                    <span className="truncate font-mono text-[0.6rem] text-(--ui-text-tertiary)">
                      {displayPath(currentCwd)}
                    </span>
                  </div>
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : (
        <div className="flex min-w-0 flex-1 items-center gap-1 px-1 py-0.5" title={displayPath(activeRepo)}>
          <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="repo" size="0.75rem" />
          <span className="min-w-0 flex-1 truncate">{label}</span>
        </div>
      )}

      {fallbackMode && (
        <span
          className="shrink-0 rounded bg-(--ui-surface-muted) px-1.5 py-0.5 text-[0.6rem] text-(--ui-text-secondary)"
          data-slot="review-turn-fallback-badge"
        >
          {c.turnDiffLabel}
        </span>
      )}

      {isPinnedAway && currentCwd?.trim() && (
        <Tip label={c.returnToChatFolder}>
          <Button
            aria-label={c.returnToChatFolder}
            className="size-5 shrink-0"
            onClick={resetReviewScopeToSession}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="arrow-left" size="0.75rem" />
          </Button>
        </Tip>
      )}
    </div>
  )
}
