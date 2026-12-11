/**
 * What Hermes is doing right now, in words a voice can use: the live engines get a quiet status
 * note ("Hermes is searching the web for …. Not done yet.") to answer "how's it going?" from, and
 * chained Voice Chat speaks a short cached line per tool kind ("Searching the web.") during a
 * long tool run.
 */

/** The tool Hermes is running (the newest unfinished tool call of the turn). */
export interface VoiceToolActivity {
  name: string
  args?: Record<string, unknown>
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
  [/^delegate_task/, 'default', 'working with a helper agent'],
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

/** What the running turn is told when the user speaks to chained Voice Chat mid-task: answer
 *  briefly, keep working. */
export function voiceAsideNote(transcript: string): string {
  return (
    `[The user just said this out loud while you work on the task: "${transcript.replace(/\s+/g, ' ').trim()}". ` +
    'It will be heard, not read: answer it in one short spoken sentence at the start of your next ' +
    'reply text (a status question gets your progress so far), then continue the task. Do not restart it.]'
  )
}

/** The quiet status note a live voice answers status questions from. */
export function voiceProgressNote(activity: VoiceToolActivity): string {
  return `Hermes is ${progressRow(activity.name)[1]}${activityDetail(activity.args)}. Not done yet.`
}
