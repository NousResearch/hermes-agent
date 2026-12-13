import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { $settingsRequestProfile } from '@/store/settings-scope'

import { agentSettingsSubpageHref } from '../../agent-settings/settings-routes'
import { SETTINGS_ROUTE } from '../../routes'
import { SettingsProfileScope, useSettingsOwner, useSettingsRequestScope } from '../profile-scope'
import { SettingsFooter } from '../settings-card'

import { DelegationRoutingSection } from './routing-section'

/** Settings › Plugins › Advanced Delegation: the plugin's own page. It is the same Routing editor Model › Subagents
 *  shows (mode picker, model and profile routes, presets, and the install / turn-on hint when the plugin is off),
 *  scoped to the profile the Settings selector edits. The subagent defaults (the Default mode's model and limits)
 *  stay on Model › Subagents, so the page ends with a link there. */
export function AdvancedDelegationSettingsPage() {
  const { t } = useI18n()
  const owner = useSettingsOwner()
  const selectedProfile = useStore($settingsRequestProfile)
  const scope = useSettingsRequestScope(selectedProfile ?? null)

  // An embedded agent editor links to its own Model › Subagents; app Settings keeps its selected profile.
  const subagentsHref = owner
    ? agentSettingsSubpageHref(owner, 'model', 'delegation')
    : `${SETTINGS_ROUTE}?tab=config:model&page=delegation`

  return (
    <>
      <SettingsProfileScope className="mb-5" />
      <DelegationRoutingSection explainUnavailable scope={scope} settingsHeading={false} />
      <SettingsFooter>
        <Button asChild className="gap-1" size="inline" variant="textStrong">
          <a data-slot="delegation-subagent-defaults-link" href={`#${subagentsHref}`}>
            {t.settings.model.subagents.routing.settingsTitle}
            <Codicon name="arrow-right" size="0.75rem" />
          </a>
        </Button>
      </SettingsFooter>
    </>
  )
}
