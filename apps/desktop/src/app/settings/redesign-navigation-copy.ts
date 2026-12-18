import { redesignCopy } from '@/i18n/redesign-copy'

/** Destination names of the redesigned global Settings rail (Figma 856:1834). Classic keeps its own. */
export interface RedesignNavigationCopy {
  accountPlan: string
  models: string
  gateways: string
  sessions: string
  about: string
  agentSettings: string
  agentSettingsDescription: string
}

const COPY: { en: RedesignNavigationCopy } = {
  en: {
    accountPlan: 'Account & Plan',
    models: 'Models',
    gateways: 'Machines',
    sessions: 'Chats & History',
    about: 'About & Updates',
    agentSettings: 'Agent settings',
    agentSettingsDescription: 'Model, safety, memory and more, per agent'
  }
}

export const redesignNavigationCopy = redesignCopy('settingsNavigation', COPY)
