import type { CorePluginSettingsPage } from '@/contrib/settings-pages'

import { AdvancedDelegationSettingsPage } from './delegation/plugin-page'
import { ADVANCED_DELEGATION_PLUGIN } from './delegation/routing-data'

/** Agent plugins whose Settings › Plugins page is core Desktop code, by manifest name.
 *
 *  For plugins whose settings live outside `plugins.entries.<id>.settings` (so a manifest `config_schema` cannot
 *  describe them) and whose editor core already ships. The entry appears whenever the plugin is installed for the
 *  Settings profile, enabled or not; the page itself says when the plugin is off. Add a plugin here only when core
 *  owns its editor: never a second copy of a page that lives elsewhere.
 *
 *  Core owns the WHOLE page: a `config_schema` the plugin also declares gets no form here, and a Desktop half's
 *  own registered page is listed beside it, not merged. Fold either in before listing a plugin that has them. */
export const CORE_OWNED_PLUGIN_SETTINGS: Readonly<Record<string, CorePluginSettingsPage>> = {
  // `delegation.backend` / `delegation.backends.*`: the Routing editor Model › Subagents also shows.
  [ADVANCED_DELEGATION_PLUGIN]: {
    icon: 'repo-forked',
    render: () => <AdvancedDelegationSettingsPage />,
    // Product name, as the manifest's `label` (the plugin list row carries only the folder name).
    title: 'Advanced Delegation'
  }
}
