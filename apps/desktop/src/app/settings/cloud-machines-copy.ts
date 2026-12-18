import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** Copy for the Hermes Cloud machines surfaces (the Machines page's Hermes Cloud section, the add
 *  editor's Cloud tab, auto-saved rows). "Machine" is the Hermes Cloud product's
 *  own noun in both shells, so this lives beside the page copy rather than in the base catalog,
 *  where classic keeps "gateway" for a Hermes backend. */
export interface CloudMachinesCopy {
  title: string
  desc: string
  editorSignedIn: string
  accountProvider: string
  accountMenu: (team: string) => string
  refresh: string
  refreshFailed: string
  providerSignOutHint: string
  loading: string
  loadFailed: string
  noGateway: string
  /** `/api/cloud/machines` is missing: the attached Hermes predates Cloud machines (no Retry). */
  tooOld: string
  retry: string
  noMachines: string
  listStale: (error: string) => string
  status: { running: string; sleeping: string; starting: string; stopped: string; error: string }
  health: { degraded: string; unhealthy: string }
  saved: string
  missing: string
  start: string
  startFailed: string
  disconnect: string
  disconnected: string
  disconnectFailed: string
  disconnectConfirmTitle: string
  disconnectConfirmDesc: (label: string, active: boolean) => string
  disconnectHandSavedDesc: (label: string, active: boolean) => string
  reconnect: string
  reconnectFailed: string
  /** Use machine woke it, but it was still starting when the switch's time ran out. */
  /** The install login predates the Cloud scope (`errorCode: cloud_scope_required`). */
  signInAgain: string
  scopeRequiredHint: string
  /** The button that starts the Nous sign-in (onboarding's Nous provider flow). */
  signInNous: string
  /** A user's open of a sleeping machine is waiting on its cold start. */
  waking: (label: string) => string
  rowTeam: (team: string) => string
  /** Remove dialog body for an auto-saved row when the gateway supports persistent disconnect. */
  removeAutoDesc: (label: string, team: string) => string
  /** Remove dialog body for an auto-saved row on an older runtime that re-adds removed rows on refresh. */
  removeAutoLegacyDesc: (label: string, team: string) => string
  /** The unified Hermes Cloud view under the Connection mode cards. */
  page: {
    savedTitle: string
    savedDesc: string
    useMachine: string
    active: string
    thisDevice: string
    thisDeviceDesc: string
    signInDesc: string
  }
  /** A refused Start, by the code POST /api/cloud/agents/:id/start answers: the portal's own refusal
   *  (passed through by status) or the gateway's (sign-in, account, reachability). */
  errors: {
    account_deletion_pending: string
    agent_manage_forbidden: string
    agent_not_found: string
    busy: string
    forbidden: string
    insufficient_balance: (minBalanceUsd: null | number) => string
    insufficient_scope: string
    internal_error: string
    invalid_agent_id: string
    migration_in_progress: string
    not_connectable: string
    not_startable: string
    org_access_denied: string
    org_not_found: string
    org_selection_required: string
    owner_left_team: string
    portal_error: string
    portal_signin_required: string
    portal_unreachable: string
    rate_limited: string
    temporarily_unavailable: string
    unknown: string
    unknown_account: string
  }
}

const usd = (locale: string, amount: number) =>
  new Intl.NumberFormat(locale, { currency: 'USD', style: 'currency' }).format(amount)

const en: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Machines your Nous account runs on Hermes Cloud. Each one is saved here, with its agents, as soon as it is ready.',
  editorSignedIn: 'Your Hermes Cloud machines are saved automatically and listed under Hermes Cloud on this page.',
  accountProvider: "This Hermes's own Nous sign-in",
  accountMenu: team => `Account options: ${team}`,
  refresh: 'Refresh',
  refreshFailed: 'Couldn’t refresh Hermes Cloud machines',
  providerSignOutHint: 'This is the account Hermes uses for models. Sign it out from Model settings.',
  loading: 'Loading Hermes Cloud machines',
  loadFailed: 'Couldn’t read your Hermes Cloud accounts.',
  tooOld: 'This Hermes is too old to list your Cloud machines. Update it to see them here.',
  noGateway: 'Hermes Cloud needs this computer’s Hermes running, and it did not answer.',
  retry: 'Try again',
  noMachines: 'No machines in this team yet.',
  listStale: error => `Couldn’t refresh (${error}). Showing the last list.`,
  status: { running: 'Running', sleeping: 'Sleeping', starting: 'Starting', stopped: 'Stopped', error: 'Error' },
  health: { degraded: 'Degraded', unhealthy: 'Unhealthy' },
  saved: 'Saved',
  missing: 'No longer in this team',
  start: 'Start',
  startFailed: 'Couldn’t start the machine',
  disconnect: 'Disconnect',
  disconnected: 'Disconnected',
  disconnectFailed: 'Couldn’t disconnect the machine',
  disconnectConfirmTitle: 'Disconnect machine',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `“${label}” will be disconnected from this app and this window will switch back to This device. Hermes won’t add it back automatically, and you can reconnect it here anytime. Your Nous account stays signed in.`
      : `“${label}” will be disconnected from this app. Hermes won’t add it back automatically, and you can reconnect it here anytime. Your Nous account stays signed in.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `“${label}” will be removed from this app and this window will switch back to This device. Your Nous account stays signed in.`
      : `“${label}” will be removed from this app. Your Nous account stays signed in.`,
  reconnect: 'Reconnect',
  reconnectFailed: 'Couldn’t reconnect the machine',
  signInAgain: 'Sign in again',
  scopeRequiredHint:
    'This sign-in predates Hermes Cloud access. Sign in to Nous again (Providers settings, or `hermes auth add nous`) to open machines from this account.',
  signInNous: 'Sign in to Nous',
  waking: label => `Waking ${label}… this can take up to a minute.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” will be disconnected from this app and Hermes won’t add it back automatically when listing ${team}’s machines. You can reconnect it from Hermes Cloud anytime.`,
  removeAutoLegacyDesc: (label, team) =>
    `“${label}” is removed from this app, but Hermes adds it back the next time it lists ${team}’s machines.`,
  page: {
    savedTitle: 'Saved Cloud machines',
    savedDesc: 'Machines you saved by hand. Use one without changing your default.',
    useMachine: 'Use machine',
    active: 'Active in this window',
    thisDevice: 'This device',
    thisDeviceDesc: 'The machine you are using right now. It is not saved as a connection.',
    signInDesc:
      'Sign Hermes in to Nous (Providers settings, or `hermes auth add nous`) and every machine on that account appears here.'
  },
  errors: {
    account_deletion_pending:
      'Your Nous account is scheduled for deletion. Restore it on Nous Portal to start machines.',
    agent_manage_forbidden: 'You can see this machine but can’t start it. Ask its owner or a team admin.',
    agent_not_found: 'This machine is no longer in this team. Refresh the list.',
    busy: 'This machine is busy with another change. Try again in a few seconds.',
    forbidden: 'Your account can’t manage Hermes Cloud machines in this team. Ask a team admin for access.',
    insufficient_balance: min =>
      min === null
        ? 'Your balance is too low to start a machine. Add credits on Nous Portal, then try again.'
        : `Starting a machine needs a balance of at least ${usd('en', min)}. Add credits on Nous Portal, then try again.`,
    insufficient_scope:
      'This sign-in can’t start machines. Sign in to Nous again (Providers settings, or `hermes auth add nous`), then try again.',
    internal_error: 'Hermes Cloud hit an error. Try again.',
    invalid_agent_id: 'Hermes Cloud doesn’t know this machine. Refresh the list.',
    migration_in_progress: 'This machine is being moved. Try again in a few minutes.',
    not_connectable: 'This machine isn’t ready to connect yet. Refresh the list once it finishes starting.',
    not_startable: 'This machine can’t be started in its current state. Refresh the list to see where it is.',
    org_access_denied: 'You no longer have access to this team. Sign in to Nous again with an account in it.',
    org_not_found: 'This team no longer exists on Hermes Cloud.',
    org_selection_required: 'This sign-in isn’t pinned to one team. Sign in to Nous again and choose a team.',
    owner_left_team: 'This machine’s owner left the team, so it can’t be started. Ask a team admin.',
    portal_error: 'Nous Portal hit an error starting this machine. Try again.',
    portal_signin_required:
      'Your Nous sign-in has expired. Sign in again (Providers settings, or `hermes auth add nous`).',
    portal_unreachable: 'Couldn’t reach Nous Portal. Check your connection, then try again.',
    rate_limited: 'Too many requests to Hermes Cloud. Wait a moment, then try again.',
    temporarily_unavailable: 'Hermes Cloud is temporarily unavailable. Try again in a moment.',
    unknown: 'Something went wrong. Try again.',
    unknown_account: 'This machine belongs to a Nous account Hermes is no longer signed in to. Refresh the list.'
  }
}


async function loadCloudMachinesLocale(locale: Exclude<BundledLocale, 'en'>): Promise<CloudMachinesCopy> {
  const mod = await import('./cloud-machines-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const cloudMachinesCopy = redesignCopyLazy('cloudMachines', en, loadCloudMachinesLocale)

export function useCloudMachinesCopy(): CloudMachinesCopy {
  return cloudMachinesCopy(useI18n().locale)
}
