import ar from './messaging/ar.json'
import de from './messaging/de.json'
import es from './messaging/es.json'
import fr from './messaging/fr.json'
import ja from './messaging/ja.json'
import ru from './messaging/ru.json'
import zhHant from './messaging/zh-hant.json'
import zh from './messaging/zh.json'
import type { BundledLocale } from './types'

interface MessagingMetadata {
  descriptions: Record<string, string>
  names: Record<string, string>
  intros: Record<string, string>
  fields: Record<string, { label?: string; help: string }>
}

// English comes from the server. Unknown platforms and fields keep their original copy.
const metadata = { ar, de, es, fr, ja, ru, zh, 'zh-hant': zhHant } satisfies Record<
  Exclude<BundledLocale, 'en'>,
  typeof ru
>

export function messagingMetadata(locale: string): MessagingMetadata | undefined {
  return Object.hasOwn(metadata, locale) ? metadata[locale as keyof typeof metadata] : undefined
}
