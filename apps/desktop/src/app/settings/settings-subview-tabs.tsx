import { type KeyboardEvent, useRef } from 'react'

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
  /** Names the tablist for screen readers ("Provider views", "Advanced views"). */
  label: string
}

const STEP: Record<string, (index: number, length: number) => number> = {
  ArrowRight: (index, length) => (index + 1) % length,
  ArrowLeft: (index, length) => (index - 1 + length) % length,
  Home: () => 0,
  End: (_index, length) => length - 1
}

/** RTL swaps the two arrow directions; Home/End stay put. */
const MIRRORED: Record<string, string> = { ArrowLeft: 'ArrowRight', ArrowRight: 'ArrowLeft' }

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
  const listRef = useRef<HTMLDivElement>(null)

  if (!usePortalShell()) {
    return null
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.metaKey || event.ctrlKey || event.altKey) {
      return
    }

    const rtl = getComputedStyle(event.currentTarget).direction === 'rtl'
    const step = STEP[(rtl && MIRRORED[event.key]) || event.key]
    const current = tabs.findIndex(tab => tab.id === value)

    if (!step || current < 0) {
      return
    }

    event.preventDefault()
    const nextTab = tabs[step(current, tabs.length)]
    onChange(nextTab.id)
    requestAnimationFrame(() =>
      listRef.current
        ?.querySelector<HTMLButtonElement>(`[role="tab"][data-tab-id="${CSS.escape(nextTab.id)}"]`)
        ?.focus()
    )
  }

  return (
    <div
      aria-label={label}
      className={cn('portal-settings-tabs', className)}
      onKeyDown={onKeyDown}
      ref={listRef}
      role="tablist"
    >
      {tabs.map(tab => {
        const selected = value === tab.id

        return (
          <button
            aria-selected={selected}
            className="portal-settings-tab"
            data-tab-id={tab.id}
            key={tab.id}
            onClick={() => onChange(tab.id)}
            role="tab"
            tabIndex={selected ? 0 : -1}
            type="button"
          >
            {tab.label}
          </button>
        )
      })}
    </div>
  )
}
