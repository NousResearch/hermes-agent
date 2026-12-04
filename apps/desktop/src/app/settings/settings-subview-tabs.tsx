import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

export interface SettingsSubviewTab<T extends string> {
  id: T
  label: string
}

interface SettingsSubviewTabsProps<T extends string> {
  onChange: (id: T) => void
  tabs: readonly SettingsSubviewTab<T>[]
  value: T
  className?: string
  label?: string
}

/** The redesign's in-page sub-view switcher: the destinations the hidden OverlayNav used to own,
 *  kept one click away on pages that would otherwise strand their siblings. Classic renders
 *  nothing — its sidebar already carries the sub-nav. */
export function SettingsSubviewTabs<T extends string>({
  className,
  label,
  onChange,
  tabs,
  value
}: SettingsSubviewTabsProps<T>) {
  if (!usePortalShell()) {
    return null
  }

  return (
    <div aria-label={label} className={cn('portal-settings-tabs', className)} role="tablist">
      {tabs.map(tab => (
        <button
          aria-selected={value === tab.id}
          className="portal-settings-tab"
          key={tab.id}
          onClick={() => onChange(tab.id)}
          role="tab"
          type="button"
        >
          {tab.label}
        </button>
      ))}
    </div>
  )
}
