/** How a bot's friendly name becomes an `@` tag. The backend's twin is `bots/roster_probe.py`. */

// Letters with no NFD decomposition that still have a plain ASCII spelling.
const NON_DECOMPOSING_LETTERS: Record<string, string> = {
  æ: 'ae',
  ß: 'ss',
  ð: 'd',
  đ: 'd',
  ł: 'l',
  ø: 'o',
  œ: 'oe',
  þ: 'th',
  ı: 'i'
}

/** Fold accents to their base letters ("gözcü" → "gozcu"). */
function foldMentionName(name: string): string {
  return name
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[æßðđłøœþı]/g, letter => NON_DECOMPOSING_LETTERS[letter] || letter)
}

const RESERVED_MENTION_FORMS = ['all', 'everyone', 'user', 'default', 'hermes']

function charsetForms(name: string): string[] {
  const slug = name.replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '')
  const collapsed = name.replace(/[^a-z0-9_-]+/g, '')

  return [...new Set([slug, collapsed])].filter(
    form => /^[a-z0-9][a-z0-9_-]*$/.test(form) && !RESERVED_MENTION_FORMS.includes(form)
  )
}

/** Taggable @-forms derived from a bot's friendly names — the core profile
 *  display name (`hermes profile rename`) and the Bot Mode title. Free text
 *  reduces to the mention charset two ways: slugified ("Research Buddy" →
 *  research-buddy, the form autocomplete inserts) and collapsed
 *  (researchbuddy). Reserved tokens are dropped so a bot renamed "Hermes"
 *  can never hijack the primary profile's @hermes alias.
 *
 *  `folded` reads accents as their base letters; `unfolded` is how mentions were
 *  built before that ("@g-zc" for "Gözcü"), so saved ones keep resolving. Resolvers
 *  give a form to the row that owns it unfolded: "José" never takes @jose from "Jose". */
export function mentionNameFormGroups(value: null | string | undefined): { folded: string[]; unfolded: string[] } {
  const name = String(value || '')
    .trim()
    .toLowerCase()

  return { folded: charsetForms(foldMentionName(name)), unfolded: charsetForms(name) }
}

export function mentionNameForms(value: null | string | undefined): string[] {
  const { folded, unfolded } = mentionNameFormGroups(value)

  return [...new Set([...folded, ...unfolded])]
}

/** The form a picker inserts for one friendly name. '' when letters would be lost
 *  ("Иван Bot" is not @bot): the caller shows the profile handle instead. */
export function mentionNameTag(value: null | string | undefined): string {
  const name = foldMentionName(
    String(value || '')
      .trim()
      .toLowerCase()
  )

  return /(?!\p{ASCII})[\p{L}\p{M}\p{N}]/u.test(name) ? '' : (charsetForms(name)[0] ?? '')
}

/** Give each form no row owns outright to the one row whose folded name spells it; null when
 *  several do. "José" answers to @jose only while nobody is called "Jose". */
export function claimFoldedForms<T>(byForm: Map<string, T | null>, formsByBot: Map<T, Set<string>>): void {
  const claims = new Map<string, T | null>()

  for (const [bot, forms] of formsByBot) {
    for (const form of forms) {
      if (!byForm.has(form)) {
        claims.set(form, claims.has(form) ? null : bot)
      }
    }
  }

  claims.forEach((bot, form) => byForm.set(form, bot))
}
