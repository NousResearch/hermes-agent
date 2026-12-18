import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The redesign's page descriptions for routed pages whose heading had none (or only a raw count),
 *  and titles that used to carry a count. Counts move to the heading row's quiet meta slot. */
export interface PageFrameCopy {
  agentsDescription: string
  libraryDescription: string
  messagingDescription: string
  schedulesDescription: string
  webhooksTitle: string
}
const en: PageFrameCopy = {
    agentsDescription:
      'Every agent on this device and the machines you connect. Open one to see and change its settings.',
    libraryDescription: 'Images, files and links your agents made or saved, all in one place.',
    messagingDescription: 'Reach your agents from the chat apps you already use, and choose who may talk to them.',
    schedulesDescription: 'Tasks your agents run on a schedule. Change what a routine does in its agent’s settings.',
    webhooksTitle: 'Webhooks'
  }
async function loadPageFrameCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<PageFrameCopy> {
  const mod = await import('./page-frame-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const pageFrameCopy = redesignCopyLazy('pageFrame', en, loadPageFrameCopyLocale)

export function usePageFrameCopy(): PageFrameCopy {
  const { locale } = useI18n()

  return pageFrameCopy(locale)
}
