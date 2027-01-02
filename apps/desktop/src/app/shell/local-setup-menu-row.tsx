import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { type SettingsOwner, settingsOwnerElsewhere } from '@/app/settings/profile-scope'
import { providerSettingsRoute } from '@/app/settings/provider-settings-route'
import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, dropdownMenuRow, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $localSetupRowFit, refreshLocalSetupEligibility } from '@/store/local-setup-offer'
import { requestRoute } from '@/store/recovery-requests'

/**
 * "Run locally" at the top of the composer's model menu, for as long as this
 * machine qualifies and nothing is set up. Every menu open re-reads eligibility (a user action, not a poll),
 * so finishing setup retires the row. A menu item, so the keyboard reaches it. `owner` is the chat's agent: the
 * offer was measured on the window's machine, so a chat on another one does not get it.
 */
export function LocalSetupMenuRow({ owner }: { owner: SettingsOwner }) {
  const fit = useStore($localSetupRowFit)
  const copy = useI18n().t.shell.modelMenu.localSetup

  useEffect(() => {
    void refreshLocalSetupEligibility()
  }, [])

  if (!fit || settingsOwnerElsewhere(owner)) {
    return null
  }

  return (
    <>
      <DropdownMenuItem
        className={cn(dropdownMenuRow, 'items-start gap-2 py-1.5')}
        data-slot="model-menu-local-setup"
        onSelect={() => requestRoute(providerSettingsRoute(owner, { view: 'local' }))}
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
      <DropdownMenuSeparator className="mx-0" />
    </>
  )
}
