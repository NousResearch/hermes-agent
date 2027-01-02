/**
 * Every redesigned-shell copy module's resolver (`./redesign-copy`), so the key export
 * (`scripts/i18n-keys.mjs`) can list their keys under `redesign.<namespace>.*` beside the catalog's
 * for `hermes plugins validate`. A new `redesignCopy(...)` module belongs here too; the module
 * itself works with packs either way, this list only feeds the validator.
 */

import { isRecord } from '@hermes/shared/i18n'

import { agentSettingsCopy } from '@/app/agent-settings/copy'
import { agentDirectoryCopy } from '@/app/agent-settings/directory-copy'
import { lightRipgrepCopy } from '@/app/agent-settings/light-ripgrep-copy'
import { lightToolsCopy } from '@/app/agent-settings/light-tools-copy'
import { overviewActionsCopy } from '@/app/agent-settings/overview-actions-copy'
import { agentOverviewCopy } from '@/app/agent-settings/overview-copy'
import { agentSettingsEditorCopy } from '@/app/agent-settings/settings-copy'
import { agentSettingsLayoutCopy } from '@/app/agent-settings/settings-layout-copy'
import { appPackCopy } from '@/app/capabilities/agents/app-pack-copy'
import { agentMarketCopy } from '@/app/capabilities/agents/market-copy'
import { connectionsCopyResolver } from '@/app/capabilities/connectors/redesign/connections-copy'
import { capabilitiesPageDescription } from '@/app/capabilities/page-copy'
import { agentCapabilityCopy } from '@/app/capabilities/ui/agent-capability-copy'
import { chatItemsCopy } from '@/app/chat/items/chat-items-copy'
import { hiddenAgentCopy } from '@/app/chat/sidebar/hidden-agent-copy'
import { portalBranchCopyFor } from '@/app/chat/sidebar/portal/portal-branch-copy'
import { pinnedEmptyCopy } from '@/app/chat/sidebar/portal/portal-pinned-empty'
import { portalProjectsCopy } from '@/app/chat/sidebar/portal/portal-projects-copy'
import { newSessionCopy } from '@/app/chat/sidebar/simplified-new-session-copy'
import { askAboutErrorCopy } from '@/app/contrib/ask-about-error-copy'
import { closedErrorCopy } from '@/app/discovery/closed-error-copy'
import { discoveryCopy } from '@/app/discovery/discovery-copy'
import { firstTimeCopy } from '@/app/discovery/first-time-copy'
import { specialistOfferCopy } from '@/app/discovery/specialist-offer-copy'
import { usageStatsCopy } from '@/app/discovery/usage-stats-copy'
import { libraryCopy } from '@/app/library/library-copy'
import { libraryHistoryCopy } from '@/app/library/library-history-copy'
import { libraryKeepCopy } from '@/app/library/library-keep-copy'
import { libraryPreviewCopy } from '@/app/library/library-preview-copy'
import { librarySelectionCopy } from '@/app/library/library-selection-copy'
import { librarySourceCopy } from '@/app/library/library-source-copy'
import { libraryTextCopy } from '@/app/library/library-text-copy'
import { pageFrameCopy } from '@/app/overlays/page-frame-copy'
import { designSystemCopy } from '@/app/redesign/design-system/design-system-copy'
import { portalStatusBarCopy } from '@/app/redesign/portal-status-bar-copy'
import { routineAskCopy } from '@/app/routines/routine-ask-copy'
import { routinesCopy } from '@/app/routines/routines-copy'
import { appearanceAdvancedCopy } from '@/app/settings/appearance-advanced-copy'
import { readingWidthLabels } from '@/app/settings/appearance-advanced-copy'
import { appearanceOverviewCopy } from '@/app/settings/appearance-overview-copy'
import { appearanceThemeCopy } from '@/app/settings/appearance-theme-copy'
import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { machineVersionCopy } from '@/app/settings/machine-version-copy'
import { rareFieldsCopy } from '@/app/settings/rare-fields-copy'
import { redesignNavigationCopy } from '@/app/settings/redesign-navigation-copy'
import { settingsHomeCopy } from '@/app/settings/settings-home-copy'
import { settingsPagesCopy } from '@/app/settings/settings-pages-copy'
import { voiceKindsCopy } from '@/app/settings/voice-kinds-copy'
import { settingDirectiveCopy } from '@/components/assistant-ui/setting-directive-copy'
import { localAgentCopy } from '@/components/local-agent/local-agent-copy'
import { lightSetupCopy } from '@/components/remote-setup/light-setup-copy'

import type { RedesignCopy } from './redesign-copy'

export const REDESIGN_COPY_MODULES: readonly RedesignCopy<unknown>[] = [
  agentCapabilityCopy,
  agentDirectoryCopy,
  agentMarketCopy,
  appPackCopy,
  agentOverviewCopy,
  agentSettingsCopy,
  agentSettingsEditorCopy,
  agentSettingsLayoutCopy,
  appearanceAdvancedCopy,
  appearanceOverviewCopy,
  appearanceThemeCopy,
  askAboutErrorCopy,
  capabilitiesPageDescription,
  chatItemsCopy,
  closedErrorCopy,
  cloudMachinesCopy,
  connectionsCopyResolver,
  designSystemCopy,
  discoveryCopy,
  firstTimeCopy,
  hiddenAgentCopy,
  libraryCopy,
  libraryHistoryCopy,
  libraryKeepCopy,
  libraryPreviewCopy,
  librarySelectionCopy,
  librarySourceCopy,
  libraryTextCopy,
  lightRipgrepCopy,
  lightSetupCopy,
  lightToolsCopy,
  localAgentCopy,
  machineVersionCopy,
  newSessionCopy,
  overviewActionsCopy,
  pageFrameCopy,
  pinnedEmptyCopy,
  portalBranchCopyFor,
  portalProjectsCopy,
  portalStatusBarCopy,
  rareFieldsCopy,
  readingWidthLabels,
  redesignNavigationCopy,
  routineAskCopy,
  routinesCopy,
  settingDirectiveCopy,
  settingsHomeCopy,
  settingsPagesCopy,
  specialistOfferCopy,
  usageStatsCopy,
  voiceKindsCopy
]

/** A tuple's slots are keys of their own (`rows.0`, `rows.1`): pack values are text only. */
function indexTuples(value: unknown): unknown {
  if (Array.isArray(value)) {
    return Object.fromEntries(value.map((slot, index) => [String(index), indexTuples(slot)]))
  }

  return isRecord(value)
    ? Object.fromEntries(Object.entries(value).map(([key, slot]) => [key, indexTuples(slot)]))
    : value
}

/** `{ [namespace]: english copy }`: the tree whose dotted leaves a pack may translate. */
export function redesignCopyEnglish(): Record<string, unknown> {
  return Object.fromEntries(REDESIGN_COPY_MODULES.map(module => [module.namespace, indexTuples(module.english)]))
}
