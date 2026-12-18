import { useEffect, useState } from 'react'

import { Checkbox } from '@/components/ui/checkbox'
import type { HermesCheckoutChange } from '@/global'
import { useI18n } from '@/i18n'
import { desktopGit } from '@/lib/desktop-git'

interface WorktreeSeedPickerProps {
  disabled: boolean
  onChange: (paths: string[]) => void
  repoPath: string
}

// Tracked edits start checked; a new file is copied only when the user checks it.
const initialSelection = (changes: HermesCheckoutChange[]) =>
  new Set(changes.filter(change => change.status !== 'untracked').map(change => change.path))

/**
 * "Bring uncommitted changes" in the new-worktree dialog: lists this
 * checkout's changed files and reports the checked ones as `seedPaths`. Git
 * only reads the source; ignored files are never listed. Local only: a remote
 * connection has no picker (its git bridge has no `seedCandidates`). Remount
 * it (`key`) when the repo changes.
 */
export function WorktreeSeedPicker({ disabled, onChange, repoPath }: WorktreeSeedPickerProps) {
  const copy = useI18n().t.sidebar.projects.handoff
  const list = desktopGit()?.seedCandidates
  const [enabled, setEnabled] = useState(false)
  const [changes, setChanges] = useState<HermesCheckoutChange[] | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())

  useEffect(() => {
    let live = true

    if (enabled && list && changes === null) {
      void list(repoPath)
        .catch(() => [])
        .then(next => {
          if (live) {
            setChanges(next)
            setSelected(initialSelection(next))
          }
        })
    }

    return () => {
      live = false
    }
  }, [changes, enabled, list, repoPath])

  useEffect(() => onChange(enabled ? [...selected] : []), [enabled, onChange, selected])

  if (!list || !repoPath) {
    return null
  }

  const toggle = (path: string, checked: boolean) =>
    setSelected(current => {
      const next = new Set(current)

      if (checked) {
        next.add(path)
      } else {
        next.delete(path)
      }

      return next
    })

  return (
    <div className="grid gap-1.5 text-sm" data-testid="worktree-seed-picker">
      <label className="flex items-center gap-2">
        <Checkbox checked={enabled} disabled={disabled} onCheckedChange={value => setEnabled(value === true)} />
        <span>{copy.seedToggle}</span>
        {enabled && changes && changes.length > 0 && (
          <span className="ml-auto text-xs text-(--ui-text-tertiary)">
            {copy.seedCount(selected.size, changes.length)}
          </span>
        )}
      </label>

      {enabled && changes !== null && (
        <>
          <p className="text-xs text-(--ui-text-tertiary)">{changes.length ? copy.seedHint : copy.seedNone}</p>
          {changes.length > 0 && (
            <ul className="grid max-h-40 gap-0.5 overflow-y-auto rounded-md border border-(--ui-stroke-tertiary) px-2 py-1.5 font-mono text-xs">
              {changes.map(change => (
                <li key={change.path}>
                  <label className="flex min-w-0 items-center gap-2">
                    <Checkbox
                      checked={selected.has(change.path)}
                      disabled={disabled}
                      onCheckedChange={value => toggle(change.path, value === true)}
                    />
                    <span className="w-16 shrink-0 text-(--ui-text-tertiary)">{copy.status[change.status]}</span>
                    <span className="truncate">{change.path}</span>
                  </label>
                </li>
              ))}
            </ul>
          )}
          {changes.some(change => change.status === 'untracked') && (
            <p className="text-xs text-(--ui-text-tertiary)">{copy.seedUntrackedHint}</p>
          )}
        </>
      )}
    </div>
  )
}
