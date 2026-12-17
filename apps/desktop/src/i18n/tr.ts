// Health: allow FILE_LINES -- locale data: translated copy for the usage-window plan UI (allowance gauges, multiplier/Free chips, the limit card), one key per string
import { FIELD_DESCRIPTIONS, FIELD_LABELS } from '@/app/settings/constants'

import { trAppTour } from './tr_app_tour'
import { trApproval } from './tr_approval'
import { trBackupTransfer } from './tr_backup_transfer'
import { trBilling } from './tr_billing'
import { trBoot } from './tr_boot'
import { trCatalog } from './tr_catalog'
import { trCatalogInstall } from './tr_catalog_install'
import { trClarify } from './tr_clarify'
import { trCloudSignIn } from './tr_cloud_sign_in'
import { trConnectorAccounts } from './tr_connector_accounts'
import { trConnectorCard } from './tr_connector_card'
import { trCronControl } from './tr_cron_control'
import { trGatewayAutostart } from './tr_gateway_autostart'
import { trGatewayHost } from './tr_gateway_host'
import { trGithubPrLink } from './tr_github_pr'
import { trInbox } from './tr_inbox'
import { trLinearIssueLink } from './tr_linear_issue'
import { trLocalModels } from './tr_local_models'
import { trMemoryLayers } from './tr_memory_layers'
import { trModelMenu } from './tr_model_menu'
import { trModelSettings } from './tr_model_settings'
import { trNotices } from './tr_notices'
import { trNotifications } from './tr_notifications'
import { trOnboarding } from './tr_onboarding'
import { trPersonalities } from './tr_personalities'
import { trPluginPreviewAccess } from './tr_plugin_preview_access'
import { trPluginUpdate } from './tr_plugin_update'
import { trPluginUpdateAll } from './tr_plugin_update_all'
import { trPreviewWeb } from './tr_preview_web'
import { trProjects } from './tr_projects'
import { trReportExport } from './tr_report_export'
import { trSandbox } from './tr_sandbox'
import { trSharedMetrics } from './tr_shared_metrics'
import { trThemePicker } from './tr_theme_picker'
import { trUninstallSection } from './tr_uninstall_section'
import { trUpdateChannel } from './tr_update_channel'
import { trUpdateWait } from './tr_update_wait'
import { trSimplifiedAgentsCopy } from './simplified-agents'
import type { TranslationOverrides } from './define-locale'
import { trIntro } from './intro-tr'
import { portalComposerCopy } from './portal-composer-copy'
import { trSimplifiedAgents } from './simplified-agents'

export const trOverrides = {
  catalog: {
    searchCategories: 'Kategorien suchen',
    noCategoryMatches: (query: string) => `Keine Kategorien entsprechen „${query}“.`,
    clearSearch: 'Suche löschen',
    showAllCategories: (count: number) => `Alle ${count} anzeigen`,
    relevance: 'Relevanz'
  },
  githubPrLink: {
    stateMerged: 'Gemergt',
    stateOpen: 'Açık',
    stateDraft: 'Yapılandırmalı',
    stateClosed: 'Kapatılmış',
    branch: 'Branch',
    privateRepo: 'Güvenli Repositiv'
  },
  linearIssueLink: {
    stateTriage: 'Triage',
    stateBacklog: 'Bağlamlı',
    stateUnstarted: 'Hazırlmış',
    stateStarted: 'İşte',
    stateCompleted: 'Bitilmiş',
    stateCanceled: 'İptal edilmiş',
    priorityUrgent: 'Acil',
    priorityHigh: 'Yüksek',
    priorityMedium: 'Orta',
    priorityLow: 'Düşük',
    priority: 'Öncelik',
    assignee: 'Satırlanmış',
    labels: 'Etiketler'
  },
  simplifiedAgents: simplifiedAgentsCopy['tr'],
  gatewayGroupOpen: {
    opening: 'Gruppenchat açılıyor…',
    lookupFailed: "Bu grup Gateway'da bulunamadı. Bir kez daha deneyin.",
    missing: 'Bu grup chat artık mevcut değil.'
  },
  sharedMetrics: trSharedMetrics,
  inbox: trInbox,
  firstRun: trFirstRun,
  intro: trIntro,
  connectors: trConnectorCard,
  connectorsPage: {
    title: 'Konnektörler',
    searchPlaceholder: (count: number) => `${count} Uygulamalar aramak`,
    filterCategory: 'Kategori',
    categoryAll: 'Tüm kategoriler',
    uncategorised: 'Ayrılmamış',
    residencyLocal: 'Bu cihazda',
    segment: {
      all: 'Tüm',
      available: 'Mevcut',
      connected: 'Bağlı',
      off: 'Çıkarmış'
    },
    group: {
      connected: 'Bağlı',
      connectedNote: 'Hata geçirilen bağlantılar önce.',
      available: 'Mevcut',
      off: 'Çıkarmış',
      offNote: 'Anlamaya devam etmeyen oturumlar korunulur.'
    }
  },
  dialog: {
    disconnect: 'Çıkış',
    disconnectTitle: (name: string) => `Çıkış ${name}?`,
    disconnectBody: 'Hermes bu hesabın olarak işe aslıyor. Her zaman tekrar bağlanabilirsiniz.',
    menuRefreshTools: 'Araçları yenile',
    moreActions: 'Diğer eylemler',
  },
}

/** Fill `{name}` placeholders without ever interpolating user content. */
export function trFormatModelPickerCopy(template: string, values: Record<string, string>): string {
  return template.replace(/\{(\w+)\}/g, (match, name: string) => values[name] ?? match)
}
