import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandItemCheck,
  CommandList
} from '@/components/ui/command'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SanitizedInput } from '@/components/ui/sanitized-input'
import type { HermesGitBranch, HermesWorktreeInclude } from '@/global'
import { useI18n } from '@/i18n'
import type { GitOwnerRoute } from '@/lib/desktop-git'
import { isSubmitEnter } from '@/lib/ime'
import { gitRef } from '@/lib/sanitize'
import { notifyError } from '@/store/notifications'
import type { AgentProfileRoute } from '@/store/profile'
import {
  $projectTree,
  $worktreeDialog,
  closeWorktreeDialog,
  listRepoBranches,
  projectIdForCwd,
  projectRootCwd,
  requestStartWorkSession,
  startWorkInRepo,
  switchBranchInRepo
} from '@/store/projects'
import { previewWorktreeInputs } from '@/store/worktree-inputs'

import { BaseBranchPicker } from './base-branch-picker'
import { WorktreeIncludePreview } from './worktree-include-preview'

interface BranchActionCopy {
  branchCreateWorktree: string
  branchOpenExisting: string
  branchSwitchHome: string
  branchTrackRemote: string
}

const branchActionLabel = (branch: HermesGitBranch, copy: BranchActionCopy) => {
  if (branch.checkedOut) {
    return copy.branchOpenExisting
  }

  if (branch.isRemote) {
    return copy.branchTrackRemote
  }

  return branch.isDefault ? copy.branchSwitchHome : copy.branchCreateWorktree
}

/**
 * The "new worktree" dialog. It is mounted exactly once, in the sidebar beside
 * ProjectDialog, and the `$worktreeDialog` atom drives it. Every entry point
 * (⌘⇧B, the kebab of the coding rail, the + button of the sidebar) publishes
 * its intent to that atom. No entry point mounts its own copy. N composers on
 * screen gave N stacked dialogs for one keypress.
 *
 * Features:
 * - Project picker: change the repo before you name the branch
 * - Branch name input, made safe as a git ref
 * - Base branch picker: a combobox with a filter
 * - Convert mode: check an existing branch out into a worktree
 * - `.worktreeinclude` preview: what the new tree gets, with a per-file opt-in
 *   for credential-like files (skipped by default)
 */
export function WorktreeDialog() {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const state = useStore($worktreeDialog)
  const open = state !== null
  const projectTree = useStore($projectTree)

  const [name, setName] = useState('')
  const [pending, setPending] = useState(false)
  const [convertMode, setConvertMode] = useState(false)
  const [branches, setBranches] = useState<HermesGitBranch[]>([])
  const [branchesLoading, setBranchesLoading] = useState(false)
  const [selectedBase, setSelectedBase] = useState('')
  // The repo that the dialog targets. It is seeded from the resolved intent.
  // This component then owns it, so the project picker can change the target
  // and the user does not reopen the dialog.
  const [repoPath, setRepoPath] = useState('')
  // Set while `repoPath` is another gateway's project: its git and its new session run there.
  const [owner, setOwner] = useState<GitOwnerRoute | undefined>()
  const [sessionOwner, setSessionOwner] = useState<AgentProfileRoute | undefined>()
  const [projectOpen, setProjectOpen] = useState(false)
  const [includes, setIncludes] = useState<HermesWorktreeInclude[]>([])
  const [approved, setApproved] = useState<ReadonlySet<string>>(new Set())

  // Every project with a working root is a valid target. The list is deduped by
  // path, because an auto project and a user project can share one folder.
  const projectOptions = useMemo(() => {
    const seen = new Set<string>()

    return projectTree.flatMap(node => {
      const path = projectRootCwd(node)

      if (!path || seen.has(path)) {
        return []
      }

      seen.add(path)

      return [{ id: node.id, label: node.label, path }]
    })
  }, [projectTree])

  // The project that owns the target repo. `repoPath` is often a linked
  // worktree, for example `<repo>/.worktrees/<branch>`, and no project row has
  // that exact path. An equality test against the rows therefore matches
  // nothing, and the label falls back to the last path segment, which is the
  // name of the BRANCH. Ask which project owns the path instead, then fall back
  // to a path match: two projects can share a folder, and the dedupe above
  // keeps only the first, so the owner's own row can be the one it dropped.
  // Another gateway's repo is none of this window's projects, even at the same path.
  const activeOption = useMemo(() => {
    if (owner) {
      return null
    }

    const ownerId = projectTree.length > 0 ? projectIdForCwd(repoPath) : null

    return projectOptions.find(o => o.id === ownerId) ?? projectOptions.find(o => o.path === repoPath) ?? null
  }, [owner, projectOptions, projectTree, repoPath])

  const activeProjectLabel = activeOption?.label ?? repoPath.split('/').pop() ?? repoPath

  // Reset to a fresh state each time the dialog opens. Apply the resolved repo
  // and the base branch that the caller selected, for example "branch off from
  // main" in the dropdown menu of the coding row.
  useEffect(() => {
    if (state) {
      setName('')
      setConvertMode(false)
      setSelectedBase(state.base ?? '')
      setRepoPath(state.repoPath)
      setOwner(state.owner)
      setSessionOwner(state.sessionOwner)
      setBranches([])
    }
  }, [state])

  // The include preview follows the target repo and the selected base (the
  // tree the checkout will hold); approvals never carry over to another repo,
  // base or a reopened dialog.
  useEffect(() => {
    let live = true
    setIncludes([])
    setApproved(new Set())

    if (open && repoPath) {
      void previewWorktreeInputs(repoPath, owner, selectedBase).then(items => live && setIncludes(items))
    }

    return () => {
      live = false
    }
  }, [open, owner, repoPath, selectedBase])

  const toggleApproved = (path: string, next: boolean) =>
    setApproved(prev => {
      const set = new Set(prev)

      if (next) {
        set.add(path)
      } else {
        set.delete(path)
      }

      return set
    })

  const onOpenChange = (next: boolean) => {
    if (!next && !pending) {
      closeWorktreeDialog()
    }
  }

  const loadBranches = useCallback(async () => {
    if (!repoPath) {
      return
    }

    setBranchesLoading(true)

    try {
      setBranches(await listRepoBranches(repoPath, owner))
    } catch {
      setBranches([])
    } finally {
      setBranchesLoading(false)
    }
  }, [owner, repoPath])

  // Give the new worktree to a fresh session, then close the dialog.
  const started = (path: string) => {
    requestStartWorkSession(path, undefined, { owner: sessionOwner ?? owner })
    closeWorktreeDialog()
  }

  const submit = async () => {
    const branch = name.trim()

    if (pending || !repoPath || !branch) {
      return
    }

    setPending(true)

    try {
      const result = await startWorkInRepo(
        repoPath,
        { approveSensitive: [...approved], base: selectedBase || undefined, branch, name: branch },
        owner
      )

      if (result) {
        started(result.path)
        setName('')
      }
    } catch (err) {
      notifyError(err, p.startWorkFailed)
    } finally {
      setPending(false)
    }
  }

  const convert = async (branch: HermesGitBranch) => {
    if (pending || !repoPath || !branch) {
      return
    }

    setPending(true)

    try {
      let result: null | { branch: string; path: string }

      if (branch.worktreePath) {
        result = { branch: branch.name, path: branch.worktreePath }
      } else if (branch.isDefault) {
        await switchBranchInRepo(repoPath, branch.name, owner)
        result = { branch: branch.name, path: repoPath }
      } else {
        result = await startWorkInRepo(repoPath, { existingBranch: branch.name }, owner)
      }

      if (result) {
        started(result.path)
      }
    } catch (err) {
      notifyError(err, p.startWorkFailed)
    } finally {
      setPending(false)
    }
  }

  const enterConvert = () => {
    setConvertMode(true)
    void loadBranches()
  }

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{convertMode ? p.convertBranchTitle : p.newWorktreeTitle}</DialogTitle>
          <DialogDescription>{convertMode ? p.convertBranchDesc : p.newWorktreeDesc}</DialogDescription>
        </DialogHeader>

        {/* Project picker: change the repo that the worktree is cut from. Show
            it only when there is another project to select. */}
        {projectOptions.length > 1 && (
          <Popover onOpenChange={setProjectOpen} open={projectOpen}>
            <PopoverTrigger asChild>
              <Button
                className="group w-full flex justify-start items-center min-w-0 gap-1.5 hover:no-underline hover:text-muted-foreground"
                disabled={pending}
                size="inline"
                variant="text"
              >
                <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="folder" size="0.8rem" />
                <span className="shrink-0">{p.worktreeProjectLabel}</span>
                <span className="truncate text-primary underline-offset-4 decoration-current/20 group-hover:underline">
                  {activeProjectLabel}
                </span>
                <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="chevron-down" size="0.75rem" />
              </Button>
            </PopoverTrigger>
            <PopoverContent
              align="start"
              className="z-(--z-modal-popover) min-w-(--radix-popover-trigger-width)"
              variant="menu"
            >
              <Command
                filter={(value, search) => (value.toLowerCase().includes(search.toLowerCase()) ? 1 : 0)}
                variant="menu"
              >
                <CommandInput autoFocus placeholder={p.worktreeProjectPlaceholder} />
                <CommandList>
                  <CommandEmpty>{p.worktreeProjectNone}</CommandEmpty>
                  <CommandGroup>
                    {projectOptions.map(option => (
                      <CommandItem
                        key={option.path}
                        onSelect={() => {
                          setRepoPath(option.path)
                          // The picker lists this window's projects.
                          setOwner(undefined)
                          setSessionOwner(undefined)
                          // The new repo has its own branches. Drop the old
                          // list and the old base, so nothing stale stays.
                          setBranches([])
                          setSelectedBase('')
                          setProjectOpen(false)
                        }}
                        value={`${option.label} ${option.path}`}
                      >
                        <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="repo" size="0.8rem" />
                        <span className="truncate">{option.label}</span>
                        <CommandItemCheck checked={option === activeOption} />
                      </CommandItem>
                    ))}
                  </CommandGroup>
                </CommandList>
              </Command>
            </PopoverContent>
          </Popover>
        )}

        {convertMode ? (
          <Command
            className="rounded-md border border-(--ui-stroke-tertiary)"
            filter={(value, search) => (value.toLowerCase().includes(search.toLowerCase()) ? 1 : 0)}
          >
            <CommandInput autoFocus disabled={pending} placeholder={p.convertBranchPlaceholder} />
            <CommandList className="max-h-64">
              <CommandEmpty>{branchesLoading ? p.branchesLoading : p.noBranches}</CommandEmpty>
              <CommandGroup>
                {branches.map(branch => (
                  <CommandItem
                    disabled={pending}
                    key={branch.name}
                    onSelect={() => void convert(branch)}
                    value={branch.name}
                  >
                    <Codicon
                      className="shrink-0 text-(--ui-text-tertiary)"
                      name={branch.isRemote ? 'repo' : 'git-branch'}
                      size="0.8rem"
                    />
                    <span className="truncate">{branch.name}</span>
                    <span className="ml-auto shrink-0 text-[0.625rem] text-(--ui-text-tertiary)">
                      {branchActionLabel(branch, p)}
                    </span>
                  </CommandItem>
                ))}
              </CommandGroup>
            </CommandList>
          </Command>
        ) : (
          <>
            <SanitizedInput
              autoFocus
              disabled={pending}
              onKeyDown={event => {
                if (isSubmitEnter(event)) {
                  event.preventDefault()
                  void submit()
                } else if (event.key === 'Escape') {
                  onOpenChange(false)
                }
              }}
              onValueChange={setName}
              placeholder={p.branchPlaceholder}
              sanitize={gitRef}
              value={name}
            />
            <BaseBranchPicker
              disabled={pending}
              // Remount on a repo change, so the picker loads the branches of
              // the new repo and does not show those of the previous project.
              key={`${owner?.connectionId ?? ''}:${repoPath}`}
              onValueChange={setSelectedBase}
              owner={owner}
              repoPath={repoPath}
              value={selectedBase}
            />
            <WorktreeIncludePreview approved={approved} disabled={pending} items={includes} onToggle={toggleApproved} />
          </>
        )}

        {convertMode ? (
          <DialogFooter className="sm:justify-start">
            <Button
              className="px-0 text-(--ui-text-secondary) hover:text-foreground"
              disabled={pending}
              onClick={() => setConvertMode(false)}
              type="button"
              variant="link"
            >
              {t.common.cancel}
            </Button>
          </DialogFooter>
        ) : (
          <DialogFooter className="sm:justify-between">
            <Button
              className="px-0 text-(--ui-text-secondary) hover:text-foreground"
              disabled={pending}
              onClick={enterConvert}
              type="button"
              variant="link"
            >
              {p.convertBranchInstead}
            </Button>
            <div className="flex items-center gap-2">
              <Button disabled={pending} onClick={() => onOpenChange(false)} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button disabled={pending || !name.trim()} onClick={() => void submit()} type="button">
                {p.startWork}
              </Button>
            </div>
          </DialogFooter>
        )}
      </DialogContent>
    </Dialog>
  )
}
