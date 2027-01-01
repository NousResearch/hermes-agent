/**
 * A gateway-injected `internal_notification` row (a Kanban card result, a
 * background process or subagent result, a hook wake) is stored as a
 * `role=user` turn written for the model. People read it as a notice: a one-line
 * title and the result, without the instructions addressed to the model.
 */

// The gateway's wrapper strings, derived from the templates and locale catalogs it builds the
// wrappers from (tests/gateway/test_desktop_notice_wrappers.py keeps the two in step).
import WRAPPERS from './notice-wrappers.json'

const REVIEW_INSTRUCTIONS = new Set(WRAPPERS.kanbanReviewInstructions)

// gateway/kanban_watchers_notifier.py (locales gateway.kanban.wake.*): the head and card
// lines, a blank line, the model's ask line with the handoff lines under it, and one
// guidance paragraph last. The words are translated; the shape is not.
const KANBAN_WAKE_RE = /^\[kanban\] \S/

// agent/completion_notices: `[IMPORTANT: …]` process/watch blocks, a batch header before
// several (gateway/session_automation.py::_FOLD_HEADER), and a hook's closing frame.
const PROCESS_ENVELOPE = '[IMPORTANT: '
const PROCESS_BLOCK_SPLIT_RE = /(?<=\])\n\n(?=\[IMPORTANT: (?:Background process |\d+ background processes completed\. ))/
// The scheduler groups ready completions; a busy chat can fold a group again.
const PROCESS_BATCH_RE = /^\[IMPORTANT: (\d+) background (?:process results arrived while this session was busy|processes completed)\. [^\]\n]+\]$/
const HOOK_END_RE = /\n\[IMPORTANT: End of shell hook output [^\n]*\]$/
const DELEGATION_ENVELOPE = '[ASYNC DELEGATION'

// cron/scheduler_delivery.py::bot_chat_message: a one-line bracket addressed to the model.
const CRON_BRIEF_RE = /^\[Cronjob "(.+)" output — [^\]\n]*\]$/

const TRANSCRIPT_LINE_RE = /\nFull live transcript \(complete tool\/assistant trace\): [^\n]*\n*$/

// agent/completion_notices/rendering.py::_frame_subagent_text: a tag, one boundary paragraph for the
// model, a blank line, the child's text. The producer defangs the tag inside that text.
const SUBAGENT_FRAME_RE = /<subagent_result>\n[^\n]*\n\n([\s\S]*?)\n<\/subagent_result>/g

export interface InternalNotice {
  title: string
  body: string
}

/** The text without the provenance footer gateway/run_notifications.py appends for the model. */
function withoutProvenanceFooter(text: string): string {
  const trimmed = text.trim()

  return trimmed.endsWith(WRAPPERS.footer) ? trimmed.slice(0, -WRAPPERS.footer.length).trim() : trimmed
}

/** The result under a process/delegation notice: only producer-owned boundaries are parsed, the
 *  model's task preamble never renders. Older backends can persist an unwrapped result. */
export function asyncResultBody(raw: string): string | undefined {
  const content = withoutProvenanceFooter(raw)
  let bodies = [content]

  if (content.startsWith(PROCESS_ENVELOPE)) {
    const batch = processBatch(content)
    bodies = [batch?.body ?? unwrapProcessBlock(content)]
  } else if (content.startsWith(DELEGATION_ENVELOPE)) {
    // Task goals can span lines; stopping at a newline leaks the next goal and transcript footer.
    const headers = content.startsWith('[ASYNC DELEGATION BATCH COMPLETE')
      ? Array.from(content.matchAll(/^--- ([✓✗⚠]) TASK (\d+\/\d+)(?:: [\s\S]*?)? {2}\(status=([^,\n)]*)[^\n]*\) ---\r?\n/gm))
      : []
    const tasks = headers.map((header, index) => {
      const [line, icon, position, status] = header
      const output = content.slice(header.index! + line.length, headers[index + 1]?.index)

      if (icon === '✓' && (status === 'completed' || status === 'success')) {
        return output
      }

      const label = status === 'failed' ? 'failed' : status === 'interrupted' ? 'interrupted' : 'incomplete'

      return `Task ${position} ${label}\n${output}`
    })

    const result = content.match(/^--- (?:RESULT|ERROR) ---\r?\n/m)

    if (tasks.length) {
      bodies = tasks
    } else if (result) {
      // One subagent's result, or a batch that failed before any task ran (`--- ERROR ---`).
      bodies = [content.slice(result.index! + result[0].length)]
    } else {
      // A fan-out child's early failure: its header and the sentence for the model, then its task lines.
      bodies = content.startsWith('[ASYNC DELEGATION TASK FAILED') ? [content.split('\n').slice(2).join('\n')] : []
    }
  }

  return (
    bodies
      .map((body, index) => {
        const output = body.startsWith('Cron job ') ? body.match(/^--- JOB OUTPUT ---\r?\n/m) : null
        const result = output ? body.slice(output.index! + output[0].length) : body

        // A child's transcript line between two task results is plumbing, as on main; the final child's
        // path stays visible (main showed it, the footer still followed it): it is the user's way into the trace.
        const shown = index < bodies.length - 1 ? result.replace(TRANSCRIPT_LINE_RE, '') : result

        return shown.replace(SUBAGENT_FRAME_RE, (_frame, report: string) => report).trim()
      })
      .filter(Boolean)
      .join('\n\n') || undefined
  )
}

function headAndBody(text: string): InternalNotice {
  const [title = '', ...lines] = text.split('\n')

  return { title, body: lines.join('\n').trim() }
}

function kanbanNotice(text: string): InternalNotice | null {
  const [card = '', ...rest] = text.split('\n\n')

  if (rest.length < 2) {
    return null
  }

  const { title, body: cardLines } = headAndBody(card)

  // Drop the guidance paragraph, the ask line that opens what is left, and a review's ask line.
  const outcome = headAndBody(rest.slice(0, -1).join('\n\n'))
    .body.split('\n')
    .filter(line => !REVIEW_INSTRUCTIONS.has(line))
    .join('\n')
    .trim()

  return { title, body: [cardLines, outcome].filter(Boolean).join('\n\n') }
}

function unwrapProcessBlock(block: string): string {
  return block.slice(block.startsWith(PROCESS_ENVELOPE) ? PROCESS_ENVELOPE.length : 0).replace(/\]$/, '')
}

// Called only after the stored kind or presentation selected a machine notice. Never infer
// authorship from a header. With ambiguous framing keep the result text instead of guessing.
function processBatch(text: string): InternalNotice | null {
  const split = text.indexOf('\n\n')
  const batch = (split < 0 ? text : text.slice(0, split)).match(PROCESS_BATCH_RE)

  if (!batch) {
    return null
  }

  const title = `${batch[1]} background process results`
  const data = split < 0 ? '' : text.slice(split + 2)
  const blocks = data.split(PROCESS_BLOCK_SPLIT_RE)
  // An older grouped result can be folded into a second completion on a busy chat.
  const results = blocks.filter(block => !PROCESS_BATCH_RE.test(block))
  const framed = results.every(block => block.startsWith('[IMPORTANT: Background process ') && block.endsWith(']'))

  if (results.length !== Number(batch[1]) || !framed) {
    return { title, body: `Batch incomplete or ambiguous.\n\n${data}`.trim() }
  }

  return { title, body: results.map(unwrapProcessBlock).join('\n\n') }
}

function processNotice(text: string): InternalNotice {
  return processBatch(text) ?? headAndBody(unwrapProcessBlock(text))
}

/** The notice of a producer shape this file knows, or null for a body it cannot place. */
function noticeOf(text: string): InternalNotice | null {
  if (text.startsWith(WRAPPERS.hookWakePrefix) && HOOK_END_RE.test(text)) {
    // The opening frame (the first line) addresses the model; the hook's own output follows it.
    return { title: WRAPPERS.hookWakeTitle, body: headAndBody(text.replace(HOOK_END_RE, '')).body }
  }

  if (text.startsWith(DELEGATION_ENVELOPE)) {
    const body = asyncResultBody(text)

    // A shape the parser does not know renders whole: words it cannot place are never dropped.
    return body === undefined ? null : { title: headAndBody(text).title.replace(/^\[|\]$/g, ''), body }
  }

  if (text.startsWith(PROCESS_ENVELOPE)) {
    return processNotice(text)
  }

  const kanban = KANBAN_WAKE_RE.test(text) ? kanbanNotice(text) : null

  if (kanban) {
    return kanban
  }

  const cron = headAndBody(text).title.match(CRON_BRIEF_RE)

  return cron ? { ...headAndBody(text), title: `Cronjob "${cron[1]}" output` } : null
}

export function internalNotificationNotice(content: string, displayText?: string): InternalNotice {
  const text = withoutProvenanceFooter(content)
  const notice = noticeOf(text)

  if (notice) {
    return displayText ? { ...notice, title: displayText } : notice
  }

  // A body no producer shape matches: its first line is the title unless a stored title replaces it,
  // and then that line is content and stays in the body.
  const unfamiliar = headAndBody(text)

  return displayText && displayText !== unfamiliar.title ? { title: displayText, body: text } : unfamiliar
}
