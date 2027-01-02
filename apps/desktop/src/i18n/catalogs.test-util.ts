/**
 * Test-only eager copy of every bundled catalog and redesign overlay. Production keeps these
 * code-split (`catalog.ts` / `redesign/index.ts` dynamic imports); the wording and coverage
 * suites read the whole table synchronously, so they import it from here and never force the
 * modules back into the app's boot graph.
 */

import { ar } from './ar'
import { BUNDLED_LOCALES, loadBundledCatalog } from './catalog'
import { de } from './de'
import { en } from './en'
import { es } from './es'
import { fr } from './fr'
import { ja } from './ja'
import { ptBR } from './pt'
import { loadRedesignOverlay } from './redesign'
import { arRedesign } from './redesign/ar'
import { deRedesign } from './redesign/de'
import { enRedesign } from './redesign/en'
import { esRedesign } from './redesign/es'
import { frRedesign } from './redesign/fr'
import { jaRedesign } from './redesign/ja'
import { ptRedesign } from './redesign/pt'
import { ruRedesign } from './redesign/ru'
import type { RedesignOverlay } from './redesign/types'
import { zhRedesign } from './redesign/zh'
import { zhHantRedesign } from './redesign/zh-hant'
import { ru } from './ru'
import type { BundledLocale, Translations } from './types'
import { zh } from './zh'
import { zhHant } from './zh-hant'

export const TEST_CATALOGS: Record<BundledLocale, Translations> = {
  en,
  zh,
  'zh-hant': zhHant,
  ja,
  ar,
  ru,
  fr,
  de,
  es,
  'pt-br': ptBR
}

export const TEST_REDESIGN_OVERLAYS: Record<BundledLocale, RedesignOverlay> = {
  en: enRedesign,
  zh: zhRedesign,
  'zh-hant': zhHantRedesign,
  ja: jaRedesign,
  ar: arRedesign,
  ru: ruRedesign,
  fr: frRedesign,
  de: deRedesign,
  es: esRedesign,
  'pt-br': ptRedesign
}

/** Fill the runtime caches, so `resolveTranslations` answers in the target locale synchronously.
 *  The vitest setup calls this once per file; a suite that needs a cold cache builds its own
 *  module graph instead (`lazy-catalogs.test.ts`). */
export async function primeBundledCopy(): Promise<void> {
  await Promise.all(BUNDLED_LOCALES.map(loadBundledCatalog))
  await Promise.all(BUNDLED_LOCALES.map(loadRedesignOverlay))
}
