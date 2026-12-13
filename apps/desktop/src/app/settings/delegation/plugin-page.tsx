import { useStore } from '@nanostores/react'

import { $settingsRequestProfile } from '@/store/settings-scope'

import { SettingsProfileScope, useSettingsRequestScope } from '../profile-scope'

import { DelegationRoutingSection } from './routing-section'

/** Settings › Plugins › Advanced Delegation: the plugin's own page. It is the same Routing editor Model › Subagents
 *  shows (mode picker, model and profile routes, presets, and the install / turn-on hint when the plugin is off),
 *  scoped to the profile the Settings selector edits. */
export function AdvancedDelegationSettingsPage() {
  const selectedProfile = useStore($settingsRequestProfile)
  const scope = useSettingsRequestScope(selectedProfile ?? null)

  return (
    <>
      <SettingsProfileScope className="mb-5" />
      <DelegationRoutingSection scope={scope} settingsHeading={false} />
    </>
  )
}
