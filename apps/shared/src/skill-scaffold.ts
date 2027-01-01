/**
 * A `/skill` invocation expands into a model-facing message that embeds the
 * whole skill body. That payload is for the agent — the UI shows the
 * invocation the user typed (`/work fix the leak`) and nothing else.
 *
 * The gateway already projects this (see `_skill_scaffold_projection` in
 * tui_gateway/server.py) and ships the result as `display` on a dispatch and
 * as the `text` of a `skill_invocation` history row. This module is the
 * client-side twin so a desktop/TUI talking to an older gateway — or any
 * future path that hands raw scaffolding to a bubble — still renders the
 * invocation instead of the body.
 *
 * The markers below mirror `agent/skill_commands.py` byte for byte.
 */

const INVOCATION_PREFIX = '[IMPORTANT: The user has invoked the '
const SINGLE_MARKER = 'The full skill content is loaded below.]'
const SINGLE_INSTRUCTION = 'The user has provided the following instruction alongside the skill invocation: '
const RUNTIME_NOTE = '\n\n[Runtime note:'
const BUNDLE_MARKER = ' skill bundle,'
const BUNDLE_INSTRUCTION = '\nUser instruction: '
const BUNDLE_SKILL_BLOCK = '\n\n[Loaded as part of the '

// The skill name is the first quoted span of the activation note, for both the
// single-skill (`work`) and the bundle (`/clean /work`) header.
const NAME_RE = new RegExp(`^${INVOCATION_PREFIX.replace(/[[\]]/g, '\\$&')}"([^"]*)"`)

// A whole sent skill turn, not a prompt that quotes its first words.
const COMPLETE_RE =
  /^\[IMPORTANT: The user has invoked the "[^"]+" (?:stacked )?skill(?:, indicating they want you to follow its instructions\.\s+The full skill content is loaded below\.\](?=[^]*\n(?:\[Skill directory: |The user has provided the following instruction alongside the skill invocation: ))| bundle, loading \d+ skills together\.(?=[^]*\nSkills loaded: ))/

/** `Review Docs` -> `review-docs`, as `slugify_skill_name` registers it. */
const slug = (name: string) =>
  name
    .toLowerCase()
    .replace(/[ _]/g, '-')
    .replace(/[^\p{L}\p{N}-]/gu, '')
    .replace(/-{2,}/g, '-')
    .replace(/^-|-$/g, '')

/** Text between `marker` and `end`, or '' when the marker is absent. */
function between(text: string, marker: string, end: string, fromEnd = false): string {
  const index = fromEnd ? text.lastIndexOf(marker) : text.indexOf(marker)

  if (index < 0) {
    return ''
  }

  const tail = text.slice(index + marker.length)
  const stop = tail.indexOf(end)

  return (stop >= 0 ? tail.slice(0, stop) : tail).trim()
}

/**
 * The invocation a scaffolded turn came from (`/work fix the leak`), or null
 * when `text` is ordinary user prose that should render as written.
 */
export function skillInvocationText(text: string): null | string {
  return invocation(text, true)
}

/** A taken-back user turn for the composer: the skill command that sent it, line breaks kept, or `text` as is. */
export function skillComposerText(text: string): string {
  return (COMPLETE_RE.test(text) && invocation(text, false)) || text
}

function invocation(text: string, oneLine: boolean): null | string {
  if (!text.startsWith(INVOCATION_PREFIX)) {
    return null
  }

  const name = (NAME_RE.exec(text)?.[1] ?? '').trim()

  if (!name) {
    return null
  }

  // A stacked call carries its typed "/a /b" keys, a plugin skill its
  // "plugin:skill" name; other names are slugged. The single-skill instruction trails the body (which may quote
  // the marker), so match it from the end.
  const label = name.startsWith('/') ? name : `/${name.includes(':') ? name : slug(name) || name}`

  const instruction = text.includes(BUNDLE_MARKER)
    ? between(text, BUNDLE_INSTRUCTION, BUNDLE_SKILL_BLOCK)
    : text.includes(SINGLE_MARKER)
      ? between(text, SINGLE_INSTRUCTION, RUNTIME_NOTE, true)
      : ''

  return instruction ? `${label} ${oneLine ? instruction.replace(/\s+/g, ' ') : instruction}` : label
}
