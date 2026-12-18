import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** Copy for the agent page's Overview, its sheets, collection pages and Instructions page
 *  (HADESK-380). Every string lives in the module, all nine bundled locales together, the same
 *  shape the rest of the redesign's copy uses. */
const en = {
  needsAttention: 'Needs your attention',
  attentionNoProvider: 'No AI provider is set up. Add one to start chatting.',
  attentionChatApp: (app: string) => `${app} is disconnected.`,
  attentionRoutine: (name: string) => `${name} failed on its last run.`,
  fix: 'Fix',
  whoItIs: 'Who it is',
  howItThinks: 'How it thinks',
  whatItCanUse: 'What it can use',
  howItWorksOnItsOwn: 'How it works on its own',
  advanced: 'Advanced',
  nameColor: 'Name & color',
  instructions: 'Instructions',
  conversationStyle: 'Conversation style',
  voice: 'Voice',
  aiModel: 'AI model',
  memory: 'Memory',
  memoryDescription: 'What it remembers between chats',
  usage: 'Usage',
  usageValue: (tokens: string) => `${tokens} tokens`,
  providers: 'AI providers & keys',
  providersDescription: 'Shared by all your agents',
  openInSettings: 'Open in Settings',
  moreSettings: 'More settings',
  contextEngineLink: 'Context engine is chosen in Memory & Context',
  noModels: 'No models are available yet.',
  settings: 'Settings',
  connectedApps: 'Connected apps',
  connectedAppsDescription: 'Apps it can read and act in, like Google Docs',
  skills: 'Skills',
  skillsDescription: 'Know-how it follows for a kind of task',
  skillsValue: (on: number, total: number) => `${on} of ${total} on`,
  actions: 'Actions',
  actionsDescription: 'Things it can do, like search the web or run code',
  actionsValue: (on: number, total: number) => `${on} of ${total} on`,
  plugins: 'Plugins',
  pluginsDescription: 'Extra features from Hermes Market',
  pluginsNone: 'None',
  runsInApp: 'Runs in the app',
  runsInAppHint: 'Switching or removing here applies to all agents.',
  websiteLogins: 'Website logins',
  websiteLoginsDescription: 'Sites it can sign in to in the built-in browser',
  chatApps: 'Chat apps',
  chatAppsDescription: 'Talk to it from Telegram, Discord or Slack',
  notSetUp: 'Not set up',
  routines: 'Routines',
  routinesDescription: 'Tasks it runs on a schedule',
  routinesValue: (n: number) => (n === 1 ? '1 routine' : `${n} routines`),
  routinesFailing: (n: number) => (n === 1 ? '1 failing' : `${n} failing`),
  askBeforeActing: 'Ask before acting',
  askBeforeActingDescription: 'When it checks with you first',
  workspace: 'Workspace',
  runtimeLimits: 'Runtime & limits',
  sheetNameColorDescription: 'How this agent looks and what it is called.',
  sheetStyleDescription: 'The personality this agent brings to every chat.',
  sheetModelDescription: 'The model this agent thinks with.',
  sheetAskDescription: 'When this agent checks with you before it acts.',
  sheetCouldNotSave: 'Couldn’t save. Your change was reverted.',
  tryAgain: 'Try again',
  defaultOption: 'Default',
  failed: 'Failed',
  findMore: 'Find more',
  turnAllOn: 'Turn all on',
  turnAllOff: 'Turn all off',
  undo: 'Undo',
  bulkDone: (count: number, on: boolean) =>
    on ? (count === 1 ? 'Turned 1 on' : `Turned ${count} on`) : count === 1 ? 'Turned 1 off' : `Turned ${count} off`,
  searchPlaceholder: (count: number, noun: string) => `Search ${count} ${noun}`,
  on: 'On',
  off: 'Off',
  needsKey: 'Needs a key',
  setUp: 'Set up',
  noItems: 'Nothing here yet.',
  saveFailed: 'Couldn’t save. The switch was put back.',
  loadFailed: 'Couldn’t load this list.',
  retry: 'Retry',
  memoryPageDescription: 'What this agent remembers between chats.',
  browserPageDescription: 'Sites this agent can sign in to in the built-in browser.',
  instructionsLeaveTitle: 'Leave without saving?',
  instructionsLeaveDescription: 'Your changes to Instructions will be lost.',
  keepEditing: 'Keep editing',
  discardChanges: 'Discard changes',
  instructionsPageDescription: 'The system prompt and persona for this agent. Every new chat starts from it.',
  generalPageDescription: 'This agent’s name, folder and management actions.',
  workspacePageDescription: 'Where this agent works and how its code runs.',
  limitsPageDescription: 'Where this agent’s commands run, and how far a run can go.',
  providersPageDescription: 'Accounts and keys this agent uses to reach models.',
  messagingPageDescription: 'Channels where you can talk to this agent outside Hermes.',
  deleteAgentTitle: (name: string) => `Delete ${name}?`,
  deleteAgentDescription:
    'This deletes the agent and its folder, with its chats, memory and skills. This can’t be undone.',
  deleteAgent: 'Delete agent',
  machineOffline: (machine: string) => `${machine} is offline. Its settings will show again once it reconnects.`,
  couldNotLoad: 'Couldn’t load',
  needsSetupSummary: (name: string, more: number) =>
    more ? `${name} and ${more} more need setup` : `${name} needs setup`,
}

export type AgentOverviewCopy = typeof en
async function loadAgentOverviewCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AgentOverviewCopy> {
  const mod = await import('./overview-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const agentOverviewCopy = redesignCopyLazy('agentOverview', en, loadAgentOverviewCopyLocale)

export function useAgentOverviewCopy() {
  const { locale } = useI18n()

  return agentOverviewCopy(locale)
}
