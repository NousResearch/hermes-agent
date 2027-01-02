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
 *  research-buddy) and collapsed (researchbuddy). Accented letters drop out
 *  ("@g-zc" for "Gözcü"): saved mentions are written in these forms, so
 *  resolvers settle them first. Reserved tokens are dropped so a bot renamed
 *  "Hermes" can never hijack the primary profile's @hermes alias. */
export function mentionNameForms(value: null | string | undefined): string[] {
  return charsetForms(
    String(value || '')
      .trim()
      .toLowerCase()
  )
}

/** The same forms with accents read as their base letters ("@gozcu"). */
export function foldedMentionNameForms(value: null | string | undefined): string[] {
  return charsetForms(
    foldMentionName(
      String(value || '')
        .trim()
        .toLowerCase()
    )
  )
}

/** The one row a token names only with accents folded; undefined for none or several. Ask it
 *  after every saved form has failed: "José" answers to @jose only while nobody is called "Jose". */
export function foldedMentionOwner<T>(
  token: string,
  rows: Iterable<T>,
  namesOf: (row: T) => Array<null | string | undefined>
): T | undefined {
  const owners = [...rows].filter(row => namesOf(row).some(name => foldedMentionNameForms(name).includes(token)))

  return owners.length === 1 ? owners[0] : undefined
}

/** The form a picker inserts for one friendly name. '' when letters would be lost
 *  ("Иван Bot" is not @bot): the caller shows the profile handle instead. */
export function mentionNameTag(value: null | string | undefined): string {
  const name = foldMentionName(
    String(value || '')
      .trim()
      .toLowerCase()
  )

  // An emoji's invisible variation selector or keycap ("Scout ✈️") is a mark too, but no lost letter.
  const letters = name.replace(/[\ufe0e\ufe0f\u20e3]/g, '')

  return /(?!\p{ASCII})[\p{L}\p{M}\p{N}]/u.test(letters) ? '' : (charsetForms(name)[0] ?? '')
}
