/**
 * What Hermes is doing right now, in words a voice can use: the live engines get a quiet status
 * note ("Status (do not read out): the task is still running, …; latest: searching the web for …")
 * to answer "how's it going?" from, and a "finished" note once the task is over, and
 * chained Voice Chat speaks a short cached line per tool kind ("Still researching, looking through
 * sources now.") during a long tool run.
 */

/** The tool Hermes is running (the newest unfinished tool call of the turn). */
export interface VoiceToolActivity {
  name: string
  args?: Record<string, unknown>
}

/** How far the running turn has got: its current tool, finished tool steps, the todo plan's
 *  progress when it keeps one, and its newest interim words. */
export interface VoiceTurnProgress {
  tool: null | VoiceToolActivity
  stepsDone: number
  todo?: { current?: string; done: number; total: number }
  commentary?: string
}

/** The chained progress line a tool maps to (one cached clip per kind and locale). */
export type VoiceProgressKind = 'code' | 'default' | 'read' | 'search'

// First match wins: [tool-name pattern, chained kind, what the status note says Hermes is doing].
const TOOL_PROGRESS: ReadonlyArray<readonly [RegExp, VoiceProgressKind, string]> = [
  [/^(web_search|search_web|google_search)/, 'search', 'searching the web'],
  [/^(web_extract|web_fetch|fetch_url|fetch)/, 'read', 'reading a web page'],
  [/^browser/, 'read', 'browsing the web'],
  [/^(terminal|execute_code|process|shell|run_)/, 'code', 'running a command'],
  [/^(read_file|search_files)/, 'default', 'reading files'],
  [/^(write_file|patch)/, 'default', 'editing files'],
  [/^delegate_task/, 'default', 'working on several parts at once'],
  [/search/, 'search', 'searching']
]

const DETAIL_MAX_CHARS = 80

function progressRow(name: string): readonly [VoiceProgressKind, string] {
  const lower = name.toLowerCase()
  const row = TOOL_PROGRESS.find(([pattern]) => pattern.test(lower))

  return row ? [row[1], row[2]] : ['default', `using ${lower.replace(/[_-]+/g, ' ').trim()}`]
}

export function voiceProgressKind(toolName: null | string): VoiceProgressKind {
  return toolName ? progressRow(toolName)[0] : 'default'
}

/** A search query or the site being read: enough for "reading Hacker News now". */
function activityDetail(args: Record<string, unknown> | undefined): string {
  const query = [args?.query, args?.q, args?.search_term].find(value => typeof value === 'string' && value.trim())

  if (typeof query === 'string') {
    return ` for "${query.replace(/\s+/g, ' ').trim().slice(0, DETAIL_MAX_CHARS)}"`
  }

  const url = [args?.url, args?.urls].flat().find(value => typeof value === 'string')

  if (typeof url === 'string') {
    try {
      return ` on ${new URL(url).hostname.replace(/^www\./, '')}`
    } catch {
      return ''
    }
  }

  return ''
}

const VOICE_ASIDE_OPENING = '[The user just said this out loud while you work on the task: "'

/** What the running turn is told when the user speaks to chained Voice Chat mid-task: answer
 *  briefly, keep working. */
export function voiceAsideNote(transcript: string): string {
  return (
    `${VOICE_ASIDE_OPENING}${transcript.replace(/\s+/g, ' ').trim()}". ` +
    'It will be heard, not read: answer it in one short spoken sentence at the start of your next ' +
    'reply text (a status question gets your progress so far), then continue the task. Do not restart it.]'
  )
}

/** A user row that is an aside note: one the turn could not take any more (it was already
 *  finishing), so the gateway ran it as its own follow-up turn. It continues the voice turn that
 *  was running; it does not start a new one. */
export function isVoiceAsideNote(text: string): boolean {
  return text.trimStart().startsWith(VOICE_ASIDE_OPENING)
}

const COMMENTARY_MAX_CHARS = 200

// Steps are counted as "taken", never "finished": a voice read "finished 9 steps" as a part of the
// task being done and told the user so.
function stepsText({ stepsDone, todo }: VoiceTurnProgress): string {
  if (todo && todo.total > 0) {
    const current = todo.current ? ` (current step: "${todo.current.slice(0, DETAIL_MAX_CHARS)}")` : ''

    return `planned steps: ${todo.done} of ${todo.total} through${current}`
  }

  return stepsDone > 0 ? `${stepsDone} step${stepsDone === 1 ? '' : 's'} taken so far` : ''
}

// Notes are labelled records, never sentences the voice could say as they stand: GPT-Live read
// "Still working, nothing is finished yet." out word for word, even ahead of the result it said next.
const NOTE_LABEL = 'Status (do not read out):'

/** The quiet status note a live voice answers status questions from ("Status (do not read out):
 *  the task is still running, nothing is finished; latest: reading a web page on rei.com; planned
 *  steps: 3 of 5 through."), or null with nothing to report yet. */
export function voiceProgressNote(progress: VoiceTurnProgress): null | string {
  const steps = stepsText(progress)
  const doing = progress.tool
    ? `latest: ${progressRow(progress.tool.name)[1]}${activityDetail(progress.tool.args)}`
    : ''
  const commentary = progress.commentary?.replace(/\s+/g, ' ').trim().slice(-COMMENTARY_MAX_CHARS)

  if (!steps && !doing && !commentary) {
    return null
  }

  const words = commentary ? `working words, not a result: "${commentary}"` : ''
  const fields = [doing, steps, words].filter(Boolean).join('; ')

  return `${NOTE_LABEL} the task is still running, nothing is finished; ${fields}.`
}

const GIST_MAX_CHARS = 220

/** The quiet note a live voice gets once the task is over, so a later "how far along are you?" is
 *  answered "That's done: …" instead of from the last progress note. `result` is what was said. */
export function voiceFinishedNote(result: null | string): string {
  const clean = result?.replace(/\s+/g, ' ').trim() ?? ''

  if (!clean) {
    return `${NOTE_LABEL} the task is finished; there was no result to say. If asked how it is going, say it is done.`
  }

  const first = clean.split(/(?<=[.!?])\s+/)[0] ?? clean
  const gist = first.length > GIST_MAX_CHARS ? `${first.slice(0, GIST_MAX_CHARS).trimEnd()}…` : first

  return (
    `${NOTE_LABEL} the task is finished and its result was already said to the user: "${gist}" ` +
    'If asked how it is going, say it is done and repeat that briefly; it is not still in progress.'
  )
}
