import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import type { HermesWorktreeInclude } from '@/global'
import { useI18n } from '@/i18n'

interface WorktreeIncludePreviewProps {
  approved: ReadonlySet<string>
  disabled?: boolean
  items: HermesWorktreeInclude[]
  onToggle: (path: string, next: boolean) => void
}

/**
 * The `.worktreeinclude` inputs a new worktree would receive, shown before it
 * is created. Plain files are copied and folders linked back to the main
 * checkout; credential-like files stay out unless their own box is checked
 * (unchecked by default, one box per path). Absent required inputs are named
 * so the user knows the new tree will not be test-ready.
 */
export function WorktreeIncludePreview({ approved, disabled, items, onToggle }: WorktreeIncludePreviewProps) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const placed = items.filter(item => item.action === 'copy' || item.action === 'link')
  const review = items.filter(item => item.action === 'review')
  const missing = items.filter(item => item.action === 'missing').map(item => item.path)

  if (!placed.length && !review.length && !missing.length) {
    return null
  }

  return (
    <div className="grid gap-1.5 text-xs" data-slot="worktree-include-preview">
      <div className="font-medium text-(--ui-text-secondary)">{p.worktreeInputsHeading}</div>
      <ul className="grid gap-1">
        {placed.map(item => (
          <li className="flex items-center gap-1.5 min-w-0" data-include-action={item.action} key={item.path}>
            <Codicon
              className="shrink-0 text-(--ui-text-tertiary)"
              name={item.action === 'link' ? 'link' : 'file'}
              size="0.75rem"
            />
            <span className="truncate font-mono">{item.path}</span>
            <span className="ml-auto shrink-0 text-(--ui-text-tertiary)">
              {item.action === 'link' ? p.worktreeInputLink : p.worktreeInputCopy}
            </span>
          </li>
        ))}
        {review.map(item => (
          <li data-include-action="review" key={item.path}>
            <label className="flex items-center gap-1.5 min-w-0 cursor-pointer">
              <Checkbox
                aria-label={item.path}
                checked={approved.has(item.path)}
                data-include-path={item.path}
                disabled={disabled}
                onCheckedChange={next => onToggle(item.path, next === true)}
              />
              <span className="truncate font-mono">{item.path}</span>
              <span className="ml-auto shrink-0 text-warning">
                {p.worktreeInputSensitive}
              </span>
            </label>
          </li>
        ))}
      </ul>
      {missing.length > 0 && (
        <div
          className="flex items-start gap-1.5 rounded-md border border-(--ui-stroke-tertiary) px-2 py-1.5 text-(--ui-text-secondary)"
          data-slot="worktree-include-missing"
          role="status"
        >
          <Codicon className="mt-0.5 shrink-0" name="warning" size="0.75rem" />
          <span>{p.worktreeInputsMissing(missing.join(', '))}</span>
        </div>
      )}
    </div>
  )
}
