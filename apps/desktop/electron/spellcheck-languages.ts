// Pick the dictionaries Chromium's spellchecker should load.
//
// Chromium accepts a word that ANY loaded dictionary knows, so a user who
// writes in two languages needs both or the second one is underlined whole.
// Take the OS preferred languages, then the app locale, and match each against
// what Chromium can download: exact tag, bare language ("es-AR" -> "es"), then
// the first regional variant ("pt" -> "pt-BR").

import type { App, Session } from 'electron'

interface SpellCheckerLanguageInputs {
  available: readonly string[]
  locale: string
  preferred: readonly string[]
}

const FALLBACK = 'en-US'

const baseOf = (tag: string): string => tag.toLowerCase().split('-')[0]

function matchLanguage(tag: string, available: readonly string[]): string | undefined {
  const find = (wanted: string) => available.find(lang => lang.toLowerCase() === wanted)

  return find(tag.toLowerCase()) ?? find(baseOf(tag)) ?? available.find(lang => baseOf(lang) === baseOf(tag))
}

function resolveSpellCheckerLanguages({ available, locale, preferred }: SpellCheckerLanguageInputs): string[] {
  const chosen: string[] = []

  for (const raw of [...preferred, locale]) {
    // POSIX locales look like "pt_BR.UTF-8"; Chromium wants "pt-BR".
    const tag = raw.trim().split(/[.@]/)[0].replace(/_/g, '-')

    // OS lists pad a regional tag with its bare language ("pt-BR", "pt").
    if (!tag || (!tag.includes('-') && chosen.some(lang => baseOf(lang) === baseOf(tag)))) {
      continue
    }

    const match = matchLanguage(tag, available)

    if (match && !chosen.includes(match)) {
      chosen.push(match)
    }
  }

  return chosen.length > 0 ? chosen : [FALLBACK]
}

/** On macOS Electron uses the native spellchecker, which ignores this list.
 *  On Windows/Linux Chromium downloads the dictionaries on demand. */
export function configureSpellChecker(app: App, session: Session, log: (line: string) => void): void {
  try {
    const languages = resolveSpellCheckerLanguages({
      available: session.availableSpellCheckerLanguages,
      locale: app.getLocale(),
      preferred: app.getPreferredSystemLanguages()
    })

    session.setSpellCheckerLanguages(languages)
    // A dictionary that finishes loading while a window's renderer is starting
    // never reaches that window. Hand it over again once the page is up;
    // setting an unchanged list is a no-op, so clear it first.
    app.on('browser-window-created', (_event, window) => {
      window.webContents.once('did-finish-load', () => {
        session.setSpellCheckerLanguages([])
        session.setSpellCheckerLanguages(languages)
      })
    })
  } catch (error) {
    log(`Spellchecker setup failed: ${error instanceof Error ? error.message : String(error)}`)
  }
}
