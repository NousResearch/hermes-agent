import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { AgentSettingsSection } from './settings-routes'

export interface EditorCopy {
  general: string
  access: string
  runtime: string
  limits: string
  browser: string
  providers: string
  safety: string
  invalid: string
  soulDescription: string
  characters: string
  voiceModeDescription: string
  voiceGroups: Record<'conversation' | 'listening' | 'speaking', string>
  voiceAdvancedDescription: string
  sttNotReady: (provider: string) => string
  sttAutomatic: (provider: string) => string
  sttAutomaticNone: string
  sttAutomaticOff: string
  sttNotInPlan: string
  sttNothingReady: string
  sttOrApiKey: string
  sttNotEntitled: string
  sttViewPlans: string
  descriptions: Record<Exclude<AgentSettingsSection, 'tools-advanced'>, string>
}

export interface GeneralCopy {
  identity: string
  nameDescription: string
  profile: string
  folder: string
  folderDescription: string
  manage: string
  duplicateDescription: string
  deleteTitle: string
  deleteDescription: string
  color: string
  colorDescription: string
  colorSwatch: string
  envKeys: string
  envKeysDescription: string
  editKeys: string
  defaultAgent: string
  defaultAgentDescription: string
  /** The default agent's own row: the switch is on and only another agent can take it over. */
  isDefaultAgentDescription: string
}
const enCopy: EditorCopy = {
    general: 'General',
    access: 'Access',
    runtime: 'Runtime',
    limits: 'Runtime & Limits',
    browser: 'Browser & Logins',
    providers: 'Providers & Keys',
    safety: 'Safety & Approvals',
    invalid: 'This setting is not part of this agent. Choose a section below.',
    soulDescription: 'Plain text or Markdown. Changes apply to new chats.',
    characters: 'Characters',
    voiceGroups: { conversation: 'Conversation', listening: 'Listening', speaking: 'Speaking' },
    voiceAdvancedDescription: 'Recording, transcription, and provider options',
    sttNotReady: provider =>
      `${provider} isn’t ready for this agent yet. Voice input fails until you finish the setup below.`,
    sttAutomatic: provider => `Automatic: ${provider}`,
    sttAutomaticNone: 'Automatic: nothing ready',
    sttAutomaticOff: 'Automatic (speech-to-text is off)',
    sttNotInPlan: 'Not in your plan',
    sttNothingReady:
      'No speech-to-text provider can run for this agent yet. Voice input fails until one is set up: Local Whisper below, or pick another provider.',
    sttOrApiKey: 'Or use an API key instead:',
    sttNotEntitled: 'Your Nous plan doesn’t include speech-to-text. Change your plan, or pick another provider.',
    sttViewPlans: 'View plans',
    voiceModeDescription:
      'There are two kinds of voice call. Live voice (GPT-Live, Grok Voice, Gemini Live) talks with you in real time and hands real tasks to the agent; it needs a ChatGPT or xAI sign-in, or an API key from OpenAI, xAI or Gemini (an OpenAI API key bills $0.05 per minute for the voice layer). Voice Chat (not live) hears you, lets the agent answer, then reads the reply aloud, using the speech-to-text and text-to-speech settings below.',
    descriptions: {
      general: 'Name, color, and where this agent runs.',
      instructions: 'The system prompt and persona for this agent. Every new chat starts from it.',
      model: 'Which models this agent uses, and what happens when one fails.',
      chat: 'How this agent talks to you and handles what you send it.',
      memory: 'What this agent remembers between chats, and how it handles long ones.',
      voice: 'How this agent listens and talks back.',
      tools: 'Turn off any tools this agent shouldn’t use.',
      skills: 'Choose the skills this agent can use.',
      plugins: 'The plugins installed for this agent.',
      messaging: 'Channels where you can talk to this agent outside Hermes.',
      schedules: 'Tasks this agent runs on a schedule, and where it sends the results.',
      safety: 'When this agent asks first, and what it can see and reach.',
      browser: 'Saved logins this agent can use, and how its browser behaves.',
      providers: 'Accounts and keys this agent uses to reach models.',
      workspace: 'Where this agent works and how its code runs.',
      limits: 'Where this agent’s commands run, and how far a run can go.'
    }
  }

const enDuplicate = 'Duplicate'

const enGeneral: GeneralCopy = {
    identity: 'Identity',
    nameDescription: 'Shown in the agent list and chat headers.',
    profile: 'Files',
    folder: 'Agent folder',
    folderDescription: 'Where this agent’s config, SOUL.md and memory live.',
    manage: 'Manage',
    duplicateDescription: 'Start a new agent from a copy of this one.',
    deleteTitle: 'Delete agent',
    deleteDescription: 'Permanently removes this agent and its settings.',
    color: 'Color',
    colorDescription: 'Tints this agent in the list.',
    colorSwatch: 'Color',
    envKeys: 'Environment keys',
    envKeysDescription: 'Variables and API keys in this agent’s .env file.',
    editKeys: 'Edit keys',
    defaultAgent: 'Default agent',
    defaultAgentDescription: 'Used for new chats when you don’t pick an agent.',
    isDefaultAgentDescription:
      'Used for new chats when you don’t pick an agent. To change it, make another agent the default.'
  }

export type AgentSettingsEditorCopy = EditorCopy & {
  duplicate: typeof enDuplicate
  generalPage: GeneralCopy
}

const en: AgentSettingsEditorCopy = {
  ...enCopy,
  duplicate: enDuplicate,
  generalPage: enGeneral
}

async function loadAgentSettingsEditorCopyLocale(
  locale: Exclude<BundledLocale, 'en'>
): Promise<AgentSettingsEditorCopy> {
  const mod = await import('./settings-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const agentSettingsEditorCopy = redesignCopyLazy('agentSettingsEditor', en, loadAgentSettingsEditorCopyLocale)

export function useAgentSettingsEditorCopy() {
  const { locale } = useI18n()

  return agentSettingsEditorCopy(locale)
}
