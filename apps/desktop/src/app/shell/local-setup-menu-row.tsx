import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { SETTINGS_ROUTE } from '@/app/routes'
import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, dropdownMenuRow, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $localSetupRowFit, dismissLocalSetupOffer, refreshLocalSetupEligibility } from '@/store/local-setup-offer'
import { requestRoute } from '@/store/recovery-requests'

/**
 * "Run locally" at the top of the composer's model menu, for as long as this
 * machine qualifies, nothing is set up, and the user has not dismissed it.
 * Every menu open re-reads eligibility (a user action, not a poll), so
 * finishing setup retires the row. A menu item, so the keyboard reaches it.
 */
export function LocalSetupMenuRow() {
  const fit = useStore($localSetupRowFit)
  const copy = useI18n().t.shell.modelMenu.localSetup

  useEffect(() => {
    void refreshLocalSetupEligibility()
  }, [])

  if (!fit) {
    return null
  }

  return (
    <>
      <DropdownMenuItem
        className={cn(dropdownMenuRow, 'items-start gap-2 py-1.5')}
        data-slot="model-menu-local-setup"
        onSelect={() => requestRoute(`${SETTINGS_ROUTE}?tab=providers&pview=local`)}
      >
        <Codicon className="mt-0.5 shrink-0 text-(--ui-accent)" name="chip" size="0.8rem" />
        <span className="min-w-0 flex-1 leading-snug">
          <span className="block font-medium text-foreground">{copy.title}</span>
          <span className="block truncate text-(--ui-text-tertiary)">
            {copy.text(fit.model.display_name, fit.model.size_label)}
          </span>
        </span>
        <span className="shrink-0 self-center text-(--ui-accent)">{copy.action}</span>
      </DropdownMenuItem>
      {/* Its own menu item, so the keyboard and screen readers reach it; set under "Set up".
          preventDefault keeps the menu open. The focused item unmounts with the row, so hand focus
          back to the search field first, or arrows and typing stop reaching the list. */}
      <DropdownMenuItem
        className={cn(dropdownMenuRow, 'justify-end py-0.5 text-(--ui-text-tertiary)')}
        data-slot="model-menu-local-setup-dismiss"
        onSelect={event => {
          event.preventDefault()
          const menu = (event.target as HTMLElement).closest<HTMLElement>('[role="menu"]')
          ;(menu?.querySelector<HTMLElement>('[data-slot="dropdown-menu-search"] input') ?? menu)?.focus()
          dismissLocalSetupOffer()
        }}
      >
        {copy.dismiss}
      </DropdownMenuItem>
      <DropdownMenuSeparator className="mx-0" />
    </>
  )
}
