import { defineLocale, type TranslationOverrides } from './define-locale'
import { introIt } from './intro-it'
import { itApp } from './it_app'
import { itAssistant } from './it_assistant'
import { itBackupTransfer } from './it_backup_transfer'
import { itCatalog } from './it_catalog'
import { itFirstRun } from './it_first_run'
import { itGatewayAutostart } from './it_gateway_autostart'
import { itGithubPrLink } from './it_github_pr'
import { itInbox } from './it_inbox'
import { itLinearIssueLink } from './it_linear_issue'
import { itModelSections, itSettingsModels } from './it_models'
import { itNotices } from './it_notices'
import { itSettings } from './it_settings'
import { itWorkspace } from './it_workspace'
import { simplifiedAgentsCopy } from './simplified-agents'

export const itOverrides = {
  ...itNotices,
  catalog: itCatalog,
  firstRun: itFirstRun,
  inbox: itInbox,
  githubPrLink: itGithubPrLink,
  linearIssueLink: itLinearIssueLink,
  gatewayAutostart: itGatewayAutostart,
  simplifiedAgents: simplifiedAgentsCopy['it'],
  intro: introIt,
  settings: {
    ...itSettings.settings,
    ...itSettingsModels.settings,
    backup: itBackupTransfer
  },
  ...itModelSections,
  ...itApp,
  ...itWorkspace,
  ...itAssistant
} satisfies TranslationOverrides

export const it = defineLocale(itOverrides)
