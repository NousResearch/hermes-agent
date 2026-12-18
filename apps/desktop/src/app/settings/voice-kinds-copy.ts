import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/**
 * The two kinds of voice call, named the same on every surface that picks or reports one:
 * live voice (one realtime model, needs the user's own sign-in or key) and Voice Chat (the
 * agent answers, speech-to-text and text-to-speech carry it). Engine names stay brand names.
 */
const en = {
  autoOption: 'Auto: live when ready',
  chatOption: 'Voice Chat (not live)',
  callLive: (engine: string) => `The call button starts live voice with ${engine}.`,
  callChat: 'The call button starts Voice Chat (not live).',
  callNotReady: (engine: string) => `The call button is set to ${engine}, which is not ready yet, so calls use Voice Chat.`,
  howToLive:
    'No live voice is set up yet. To make calls live, sign in to a Nous account with paid access (GPT-Live runs on it), or get one of the engines below ready.',
  ready: 'Ready',
  readyNous: 'Ready: signed in to Nous',
  notReady: 'Not set up',
  needsSignInOrKey: (account: string, vendor: string) => `Needs: ${account} sign-in or ${vendor} API key`,
  needsNousOrSignInOrKey: (account: string, vendor: string) => `Needs: Nous sign-in, ${account} sign-in or ${vendor} API key`,
  needsKey: (vendor: string) => `Needs: ${vendor} API key`,
  menuLive: (engine: string) => `Calls use live voice (${engine})`,
  menuChat: 'Calls use Voice Chat (not live)',
  menuLiveHint: 'Live voice needs a Nous account with paid access, a ChatGPT sign-in, or an OpenAI, xAI or Gemini key'
}

export type VoiceKindsCopy = typeof en
async function loadVoiceKindsCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<VoiceKindsCopy> {
  const mod = await import('./voice-kinds-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const voiceKindsCopy = redesignCopyLazy('voiceKinds', en, loadVoiceKindsCopyLocale)

export function useVoiceKindsCopy(): VoiceKindsCopy {
  const { locale } = useI18n()

  return voiceKindsCopy(locale)
}
