import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

type Row = readonly [title: string, description: string]

/** Agent › Settings page layout copy (Figma 895:*): card group names, the one-line summary under
 *  each Advanced disclosure, and the titles/descriptions of the primary rows drawn on each page. */
export interface AgentSettingsLayoutCopy {
  groups: { responses: string; memory: string; longChats: string; project: string; execution: string }
  summaries: Record<
    'model' | 'chat' | 'memory' | 'workspace' | 'limits' | 'safety' | 'browser' | 'providers' | 'tools',
    string
  >
  rows: Record<string, Row>
}
const en: AgentSettingsLayoutCopy = {
    groups: {
      responses: 'Responses',
      memory: 'Memory',
      longChats: 'Long chats',
      project: 'Project',
      execution: 'Execution'
    },
    summaries: {
      model: 'Context window, subagents and multi-model setups',
      chat: 'Attachments and timezone',
      memory: 'Budgets and compression tuning',
      workspace: 'Repository discovery, shell environment and file limits',
      limits: 'Retries, timeouts and output limits',
      safety: 'Timeouts, allowlists and recovery',
      browser: 'Browser profile and private network access',
      providers: 'Custom endpoints and environment variables',
      tools: 'API keys and endpoints for the services some toolsets call'
    },
    rows: {
      'display.personality': ['Personality', 'The default style for new chats. You can still steer tone in any chat.'],
      'display.show_reasoning': ['Show reasoning', 'How the model’s thinking appears, when it shares it.'],
      'memory.memory_enabled': ['Persistent memory', 'Save durable memories that help future chats.'],
      'memory.user_profile_enabled': ['User profile', 'Keep a compact profile of your preferences.'],
      'memory.provider': ['Memory provider', 'Where memories are stored.'],
      'context.engine': ['Context engine', 'What keeps long chats within the model’s context.'],
      'compression.enabled': ['Auto-compression', 'Summarize older context when a chat gets long.'],
      'stt.enabled': ['Speech to text', 'Turn your voice messages into text.'],
      'stt.provider': ['Speech-to-text provider', 'Transcribes what you say.'],
      'voice.auto_tts': ['Read responses aloud', 'Speak this agent’s replies automatically.'],
      'tts.provider': ['Text-to-speech provider', 'Turns replies into speech.'],
      'terminal.cwd': ['Working directory', 'Default folder for this agent’s tool and terminal work.'],
      'code_execution.mode': ['Code execution mode', 'How strictly code stays inside the current project.'],
      'terminal.backend': ['Execution backend', 'Where terminal commands run.'],
      'agent.max_turns': ['Max agent steps', 'Most tool-calling turns before a run stops.'],
      vault: ['Passwords & logins', 'Credentials the browser agent can use.']
    }
  }
async function loadAgentSettingsLayoutCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AgentSettingsLayoutCopy> {
  const mod = await import('./settings-layout-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const agentSettingsLayoutCopy = redesignCopyLazy('agentSettingsLayout', en, loadAgentSettingsLayoutCopyLocale)

export function useAgentSettingsLayoutCopy(): AgentSettingsLayoutCopy {
  const { locale } = useI18n()

  return agentSettingsLayoutCopy(locale)
}
