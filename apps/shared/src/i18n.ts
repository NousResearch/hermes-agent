// Locale scaffolding shared by the desktop and web i18n layers. Generic over the
// translation catalog type: each app supplies its own `Translations`/`en` and
// wraps `mergeTranslations` in a one-line `defineLocale`.

/** Partial-locale shape: every key optional, but functions/arrays are atomic and
 *  unknown keys still fail the type-check. */
export type TranslationOverride<T> = T extends (...args: never[]) => string
  ? T
  : T extends readonly unknown[]
    ? T
    : T extends string
      ? string
      : T extends object
        ? { [K in keyof T]?: TranslationOverride<T[K]> }
        : T

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Deep-merge a partial locale over the English base: nested records recurse,
 *  everything else (strings, functions, arrays) is replaced wholesale. */
export function mergeTranslations<T>(base: T, overrides: TranslationOverride<T> | undefined): T {
  if (!isRecord(base) || !isRecord(overrides)) {
    return (overrides ?? base) as T
  }

  const result: Record<string, unknown> = { ...base }

  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined) {
      continue
    }

    const baseValue = result[key]
    result[key] = isRecord(baseValue) && isRecord(value) ? mergeTranslations(baseValue, value) : value
  }

  return result as T
}

/** Render a language-pack template with POSITIONAL placeholders (`{0}`, `{1}`)
 *  against the arguments the English function entry would have received. A
 *  pack author writes `"{0} of {1} tools on"` for `(on, total) => …`; an
 *  index the template names but the call didn't supply renders empty. */
export function formatPositional(template: string, args: readonly unknown[]): string {
  return template.replace(/\{(\d+)\}/g, (_match, index: string) => {
    const value = args[Number(index)]

    return value === undefined || value === null ? '' : String(value)
  })
}

/** Copy around one element a component renders itself (a styled branch name): `{0}` marks where
 *  it goes, and a language may put words on either side of it (`'{0} から分岐'`). It is plain text
 *  so a language pack can carry it; `splitSlotTemplate` turns it into the text on each side. */
export type SlotTemplate = `${string}{0}${string}`

/** The text before and after the first `{0}` of slot copy. Pack text without the slot keeps all
 *  of it before the element, so the words still show. */
export function splitSlotTemplate(template: string): { after: string; before: string } {
  const slot = template.indexOf('{0}')

  return slot < 0
    ? { after: '', before: template }
    : { after: template.slice(slot + 3), before: template.slice(0, slot) }
}

type Message = (...args: unknown[]) => string

/** Separates a function message's key from one of its cases in a pack: `cron.count#0:one`. */
export const MESSAGE_CASE_SEPARATOR = '#'

/** One condition of a message case, on the call argument at `arg`: equal to a number (`0=1`), in a
 *  CLDR plural category of the pack's language (`0:few`), or empty (`0:none`: undefined, null, `''`
 *  or `false`). */
export type MessageCaseCondition =
  | { arg: number; kind: 'category'; category: Intl.LDMLPluralRule }
  | { arg: number; kind: 'exact'; value: number }
  | { arg: number; kind: 'none' }

const CONDITION_RE = /^(\d+)(?:=(-?\d+)|:(zero|one|two|few|many|other|none))$/

/** The conditions of a case: `*` is the default case (none), others join conditions with `&`
 *  (`0=1&1:none`). Null for text that is not a case, so a typo never matches every call. */
export function parseMessageCase(text: string): MessageCaseCondition[] | null {
  if (text === '*') {
    return []
  }

  const conditions: MessageCaseCondition[] = []

  for (const part of text.split('&')) {
    const match = CONDITION_RE.exec(part)

    if (!match) {
      return null
    }

    const arg = Number(match[1])

    if (match[2] !== undefined) {
      conditions.push({ arg, kind: 'exact', value: Number(match[2]) })
    } else if (match[3] === 'none') {
      conditions.push({ arg, kind: 'none' })
    } else {
      conditions.push({ arg, kind: 'category', category: match[3] as Intl.LDMLPluralRule })
    }
  }

  return conditions
}

/** A number argument, or a numeric string (some call sites pass counts as text). */
function numericArg(value: unknown): null | number {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null
  }

  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)

    return Number.isFinite(parsed) ? parsed : null
  }

  return null
}

const pluralRules = new Map<string, Intl.PluralRules>()

/** CLDR plural rules for a pack's language id; unsupported or invalid ids fall back to English. */
function pluralRulesFor(locale: string): Intl.PluralRules {
  let rules = pluralRules.get(locale)

  if (!rules) {
    try {
      rules = new Intl.PluralRules([locale, 'en'])
    } catch {
      rules = new Intl.PluralRules('en')
    }

    pluralRules.set(locale, rules)
  }

  return rules
}

function holds(condition: MessageCaseCondition, args: readonly unknown[], rules: Intl.PluralRules): boolean {
  const value = args[condition.arg]

  if (condition.kind === 'none') {
    return value === undefined || value === null || value === '' || value === false
  }

  const number = numericArg(value)

  if (number === null) {
    return false
  }

  return condition.kind === 'exact' ? number === condition.value : rules.select(number) === condition.category
}

interface MessageCase {
  key: string
  conditions: MessageCaseCondition[]
  template: string
}

/** Which case a call takes when several hold: more conditions first, then more exact numbers,
 *  then key order, so the outcome never depends on the order a pack lists them in. */
function caseOrder(a: MessageCase, b: MessageCase): number {
  const exact = (c: MessageCase) => c.conditions.filter(condition => condition.kind === 'exact').length

  return (
    b.conditions.length - a.conditions.length || exact(b) - exact(a) || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0)
  )
}

/**
 * A function message from a pack's cases of it (`{ '0=1': '1 Datei', '*': '{0} Dateien' }`): the
 * first case whose conditions all hold renders its positional template; a call no case covers
 * renders `below`, the message the pack overlays. Pure data: a case is text and a condition is
 * one of three comparisons, so a pack never runs code. Malformed cases are ignored.
 */
export function messageFromCases(cases: Readonly<Record<string, string>>, locale: string, below: Message): Message {
  const ordered = Object.entries(cases)
    .flatMap(([key, template]) => {
      const conditions = parseMessageCase(key)

      return conditions ? [{ key, conditions, template }] : []
    })
    .sort(caseOrder)

  if (!ordered.length) {
    return below
  }

  const rules = pluralRulesFor(locale)

  return (...args: unknown[]) => {
    const hit = ordered.find(entry => entry.conditions.every(condition => holds(condition, args, rules)))

    return hit ? formatPositional(hit.template, args) : below(...args)
  }
}

/** Where the base catalog holds a function (`(n) => string`) and a pack
 *  supplies a plain string, wrap the string into a positional formatter so
 *  the merged catalog keeps the base's call shape. A pack line
 *  `<key>#<case>` is one case of function `<key>` (`messageFromCases`), for
 *  copy whose words depend on an argument (plural forms, an optional part);
 *  the pack's language (`locale`) picks the plural categories. Records
 *  recurse; every other shape passes through untouched (a string over a
 *  string, a function over a function, arrays wholesale). Packs come from
 *  YAML, which cannot express functions — this is the only bridge between
 *  the two. A client without case support sees `<key>#<case>` as a key no
 *  code reads, so its English stays. */
export function adaptStringOverrides(base: unknown, overrides: unknown, locale = 'en'): unknown {
  if (typeof base === 'function' && typeof overrides === 'string') {
    return (...args: unknown[]) => formatPositional(overrides, args)
  }

  if (!isRecord(base) || !isRecord(overrides)) {
    return overrides
  }

  const result: Record<string, unknown> = {}
  const cases = new Map<string, Record<string, string>>()

  for (const [key, value] of Object.entries(overrides)) {
    const split = key.indexOf(MESSAGE_CASE_SEPARATOR)

    if (split > 0 && typeof value === 'string' && !Object.hasOwn(base, key)) {
      const name = key.slice(0, split)
      cases.set(name, { ...cases.get(name), [key.slice(split + 1)]: value })
    } else {
      result[key] = adaptStringOverrides(base[key], value, locale)
    }
  }

  for (const [name, entries] of cases) {
    const below = result[name] ?? base[name]

    if (typeof base[name] === 'function' && typeof below === 'function') {
      result[name] = messageFromCases(entries, locale, below as Message)
    }
  }

  return result
}

/** Message leaf a language pack can carry after parsing (YAML is text-only). */
export type FlatMessages = Record<string, string>

/** `{ "a.b.c": "x" }` → `{ a: { b: { c: "x" } } }`. Keys are split on `.`,
 *  except where `base` (the catalog the pack overlays) has a key that itself
 *  contains dots (`keybinds.actions["session.slot.1"]`): at each level the
 *  longest segment run naming an existing base key wins, so dotted leaf keys
 *  round-trip. A flat key that collides with an earlier branch is dropped
 *  rather than clobbering it, so one bad line can't erase a subtree. */
export function unflattenMessages(flat: FlatMessages, base?: unknown): Record<string, unknown> {
  const root: Record<string, unknown> = {}

  for (const [path, value] of Object.entries(flat)) {
    const parts = path.split('.')
    let cursor = root
    let guide: unknown = base
    let index = 0

    while (index < parts.length) {
      // Prefer the longest run of segments that names a key in the base guide;
      // without a guide (or a match) fall back to one segment at a time.
      let take = 1

      if (isRecord(guide)) {
        for (let end = parts.length; end > index; end -= 1) {
          if (Object.hasOwn(guide, parts.slice(index, end).join('.'))) {
            take = end - index

            break
          }
        }
      }

      const key = parts.slice(index, index + take).join('.')
      index += take
      const last = index >= parts.length

      if (last) {
        if (!isRecord(cursor[key])) {
          cursor[key] = value
        }

        break
      }

      const next = cursor[key]

      if (next === undefined) {
        const branch: Record<string, unknown> = {}
        cursor[key] = branch
        cursor = branch
      } else if (isRecord(next)) {
        cursor = next
      } else {
        break
      }

      guide = isRecord(guide) ? guide[key] : undefined
    }
  }

  return root
}

/** Every leaf's dotted path, sorted. Function-valued leaves are keys too
 *  (a pack overrides them with a positional-placeholder string); arrays are
 *  one leaf. This is the key set `locales/_keys.<surface>.json` publishes for
 *  pack validation. */
export function flattenMessageKeys(tree: unknown, prefix = ''): string[] {
  if (!isRecord(tree)) {
    return prefix ? [prefix] : []
  }

  const keys: string[] = []

  for (const [key, value] of Object.entries(tree)) {
    const path = prefix ? `${prefix}.${key}` : key

    if (isRecord(value)) {
      keys.push(...flattenMessageKeys(value, path))
    } else {
      keys.push(path)
    }
  }

  return keys.sort()
}

// Endonyms (native names) for the language pickers so users recognize their
// language regardless of the current UI language. No country flags: languages
// are not countries (English ≠ GB, Portuguese ≠ PT, Chinese variants ≠ any
// single jurisdiction). Desktop supports a subset of these ids; web all of them.
export const LOCALE_ENDONYMS = {
  af: 'Afrikaans',
  ar: 'العربية',
  de: 'Deutsch',
  en: 'English',
  es: 'Español',
  fr: 'Français',
  ga: 'Gaeilge',
  hu: 'Magyar',
  it: 'Italiano',
  ja: '日本語',
  ko: '한국어',
  pt: 'Português',
  ru: 'Русский',
  tr: 'Türkçe',
  uk: 'Українська',
  zh: '简体中文',
  'zh-hant': '繁體中文'
} as const satisfies Record<string, string>

export type EndonymLocale = keyof typeof LOCALE_ENDONYMS

/** Locales whose script flows right-to-left; drives `<html dir>` so Tailwind's
 *  logical utilities (ms-/me-, ps-/pe-) flip. */
export const RTL_LOCALES: ReadonlySet<string> = new Set<EndonymLocale>(['ar'])

/** Mirror the active locale onto `<html lang dir>`. No-op without a document
 *  (SSR, tests). `rtl` lets a registry that knows more locales than
 *  `RTL_LOCALES` (a plugin-registered language) decide the direction. */
export function applyDocumentLocale(locale: string, rtl: boolean = RTL_LOCALES.has(locale)): void {
  if (typeof document === 'undefined') {
    return
  }

  document.documentElement.lang = locale
  document.documentElement.dir = rtl ? 'rtl' : 'ltr'
}
