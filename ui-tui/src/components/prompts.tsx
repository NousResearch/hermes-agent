import { Ansi, Box, Text, useInput, useStdout, wrapAnsi } from '@hermes/ink'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { $clarifyPages, $writingPastCard } from '../app/overlayStore.js'
import { messages } from '../i18n/runtime.js'
import { useT } from '../i18n/useT.js'
import { approvalInclude } from '../lib/approvalJobs.js'
import { clarifyMarkdown } from '../lib/clarifyMarkdown.js'
import { clarifyAnswerText, clarifyRevisitState } from '../lib/text.js'
import type { Theme } from '../theme.js'
import type { ApprovalReq, ClarifyReq, ConfirmReq } from '../types.js'

import { chipRowProps } from './overlayPrimitives.js'
import { TextInput } from './textInput.js'

const APPROVAL_OPTS = ['once', 'session', 'always', 'deny'] as const
// The backend forbids a permanent allow for this prompt, so drop "always".
const APPROVAL_OPTS_NO_ALWAYS = APPROVAL_OPTS.filter(o => o !== 'always')
const APPROVAL_OPTS_SMART_DENY = ['once', 'deny'] as const

interface ApprovalCard {
  body: string
  labels: Record<ApprovalChoice, string>
  title: string
}

// The card per approval kind; an unknown kind draws the command card.
const APPROVAL_CARDS: Record<string, (req: ApprovalReq) => ApprovalCard> = {
  command: req => {
    const p = messages().prompt.approval

    return {
      body: req.command,
      labels: { always: p.always, deny: p.deny, once: p.once, session: p.session, tell: p.tell },
      title: `${p.title} · ${req.description}`
    }
  },
  // A new scheduled job: the description says what runs and when; its command is a synthetic placeholder.
  schedule: req => {
    const p = messages().prompt.approval
    const s = p.schedule

    return {
      body: req.description,
      labels: { always: s.always, deny: p.deny, once: s.once, session: s.session, tell: p.tell },
      title: req.jobs ? s.batchTitle : s.title
    }
  },
  // An edit of an existing job: the description lists each change; only allow / deny are offered.
  schedule_edit: req => {
    const p = messages().prompt.approval
    const s = p.schedule

    return {
      body: req.description,
      labels: { always: s.always, deny: p.deny, once: s.once, session: s.session, tell: p.tell },
      title: s.editTitle
    }
  },
  // One paid job: the description is what it costs; only allow / deny are offered.
  spend: req => ({ ...APPROVAL_CARDS.schedule_edit!(req), title: messages().prompt.approval.spendTitle })
}

export const approvalCard = (req: ApprovalReq): ApprovalCard =>
  (req.kind && Object.hasOwn(APPROVAL_CARDS, req.kind) ? APPROVAL_CARDS[req.kind]! : APPROVAL_CARDS.command!)(req)

const CMD_PREVIEW_LINES = 10

/**
 * The page of wrapped command lines on screen. A command longer than one page
 * is paged with `v` (wrapping back to the top), so every line of what will run
 * can be read in the panel before a choice is made.
 */
export function commandPage(total: number, page: number, size = CMD_PREVIEW_LINES) {
  const pages = Math.max(1, Math.ceil(total / size))
  const start = (page % pages) * size

  return { end: Math.min(total, start + size), pages, start }
}

// `tell` is local to this prompt: it answers the gateway with a plain deny, after steering the typed
// instruction into the running turn (#25693).
type ApprovalChoice = 'always' | 'deny' | 'once' | 'session' | 'tell'

export function approvalOptions(req: ApprovalReq): readonly ApprovalChoice[] {
  if (req.choices) {
    // The gateway decides which choices exist; the numbering stays the familiar one (Deny last).
    return APPROVAL_OPTS.filter(choice => req.choices!.includes(choice))
  }

  if (req.smartDenied) {
    return APPROVAL_OPTS_SMART_DENY
  }

  return req.allowPermanent === false ? APPROVAL_OPTS_NO_ALWAYS : APPROVAL_OPTS
}

/** The rows the prompt shows: the gateway's choices, plus "No, and tell Hermes…" wherever Deny is one. */
export function approvalRows(req: ApprovalReq): readonly ApprovalChoice[] {
  const opts = approvalOptions(req)

  return opts.includes('deny') ? [...opts, 'tell'] : opts
}

type ApprovalKey = {
  downArrow?: boolean
  escape?: boolean
  return?: boolean
  upArrow?: boolean
}

type ApprovalAction =
  | { kind: 'choose'; choice: ApprovalChoice }
  | { kind: 'move'; delta: -1 | 1 }
  | { kind: 'noop' }
  | { kind: 'page' }

/** How long a prompt must have been on screen before a key may approve it. */
export const APPROVAL_KEY_GRACE_MS = 500

/** `deny` and `tell` (which answers with a deny) never approve, so they are live from the first frame. */
const tooEarly = (choice: ApprovalChoice, ageMs: number) =>
  choice !== 'deny' && choice !== 'tell' && ageMs < APPROVAL_KEY_GRACE_MS

/**
 * Pure key-dispatch for the approval prompt — exported so the regression
 * matrix (Esc, Ctrl+C-equivalent, number keys, Enter, ↑↓) is testable
 * without mounting React + Ink + a fake stdin.  The component just maps the
 * action onto its own state setters.
 *
 * Esc and number keys both terminate the prompt; Esc maps to deny (parity
 * with the global Ctrl+C handler that already calls cancelOverlayFromCtrlC
 * for approvals).  Numbers 1..opts.length pick the labelled choice.  Enter
 * confirms the current selection.  ↑/↓ moves the selection within bounds.
 * `v` pages a long command (a no-op when it fits on one page).
 *
 * `ageMs` is how long the prompt has been on screen: for the first
 * APPROVAL_KEY_GRACE_MS an Enter or digit that would APPROVE is dropped (a
 * keystroke meant for the composer landed on a prompt that just appeared);
 * deny stays live.
 */
export function approvalAction(
  ch: string,
  key: ApprovalKey,
  sel: number,
  opts: readonly ApprovalChoice[] = APPROVAL_OPTS,
  ageMs = Infinity
): ApprovalAction {
  if (key.escape) {
    return { kind: 'choose', choice: 'deny' }
  }

  const n = parseInt(ch, 10)

  if (n >= 1 && n <= opts.length) {
    return tooEarly(opts[n - 1]!, ageMs) ? { kind: 'noop' } : { kind: 'choose', choice: opts[n - 1]! }
  }

  if (key.return) {
    return tooEarly(opts[sel]!, ageMs) ? { kind: 'noop' } : { kind: 'choose', choice: opts[sel]! }
  }

  if (ch === 'v' || ch === 'V') {
    return { kind: 'page' }
  }

  if (key.upArrow && sel > 0) {
    return { kind: 'move', delta: -1 }
  }

  if (key.downArrow && sel < opts.length - 1) {
    return { kind: 'move', delta: 1 }
  }

  return { kind: 'noop' }
}

type BatchApprovalAction = ApprovalAction | { kind: 'toggle'; job: number }

/**
 * Key dispatch for a batched schedule card: the cursor runs over the job rows (`0..jobCount-1`)
 * then the choice rows. Number keys and Space (or Enter on a job row) toggle a job, so choices are
 * picked with ↑/↓ + Enter; Esc still denies and `v` still pages. The cursor starts on the first
 * choice, so an approving Enter waits out the same `ageMs` window as `approvalAction`.
 */
export function batchApprovalAction(
  ch: string,
  key: ApprovalKey,
  cursor: number,
  jobCount: number,
  opts: readonly ApprovalChoice[],
  ageMs = Infinity
): BatchApprovalAction {
  if (key.escape) {
    return { kind: 'choose', choice: 'deny' }
  }

  const n = parseInt(ch, 10)

  if (n >= 1 && n <= jobCount) {
    return { kind: 'toggle', job: n - 1 }
  }

  if ((ch === ' ' || key.return) && cursor < jobCount) {
    return { kind: 'toggle', job: cursor }
  }

  if (key.return) {
    const choice = opts[cursor - jobCount]!

    return tooEarly(choice, ageMs) ? { kind: 'noop' } : { kind: 'choose', choice }
  }

  if (ch === 'v' || ch === 'V') {
    return { kind: 'page' }
  }

  if (key.upArrow && cursor > 0) {
    return { kind: 'move', delta: -1 }
  }

  if (key.downArrow && cursor < jobCount + opts.length - 1) {
    return { kind: 'move', delta: 1 }
  }

  return { kind: 'noop' }
}

/** Rows the app keeps outside a prompt (status bar, composer edge). */
const APPROVAL_OUTSIDE_ROWS = 4

/**
 * How a batched card fits `rows` terminal rows: a window of job rows that keeps the cursor on screen
 * (`jobStart..jobEnd`, with "more" markers when it scrolls) and the body page size. The title, the
 * count line, every choice and the hint always render, so a short terminal never hides Allow/Deny;
 * whatever is cut stays reachable (↑/↓ scrolls the jobs, `v` pages the text).
 */
export function batchApprovalLayout(rows: number, jobCount: number, optCount: number, cursor: number, hintRows = 1) {
  // border 2 + title 1 + count line 1 + job margin 1 + blank 1 + every choice + the hint
  const fixed = 6 + optCount + hintRows
  // What is left holds the body (>= 1 line + its pager line), the job rows and their "more" markers.
  const room = Math.max(4, rows - APPROVAL_OUTSIDE_ROWS - fixed)
  const scrolls = jobCount + 2 > room
  const window = scrolls ? Math.max(1, room - 4) : jobCount
  const bodyLines = Math.max(1, Math.min(CMD_PREVIEW_LINES, room - window - (scrolls ? 2 : 0) - 1))
  const centered = cursor < jobCount ? cursor - Math.floor((window - 1) / 2) : jobCount - window
  const jobStart = Math.max(0, Math.min(jobCount - window, centered))

  return { bodyLines, jobEnd: jobStart + window, jobStart }
}

/** A batched card's job rows: the window `fit` keeps on screen, its "more" markers and the count line. */
function BatchJobRows({ fit, jobs, kept, sel, t }: {
  fit: ReturnType<typeof batchApprovalLayout>
  jobs: NonNullable<ApprovalReq['jobs']>
  kept: ReadonlySet<number>
  sel: number
  t: Theme
}) {
  const T = useT()

  return (
    <Box flexDirection="column" marginTop={1}>
      {fit.jobStart > 0 ? <Text color={t.color.muted}>{T.prompt.approval.schedule.jobsAbove(fit.jobStart)}</Text> : null}
      {jobs.slice(fit.jobStart, fit.jobEnd).map((job, offset) => {
        const i = fit.jobStart + offset

        return (
          <Text key={job.index} wrap="truncate-end">
            <Text color={t.color.text} {...chipRowProps(t, sel === i)}>
              {sel === i ? '▸ ' : '  '}
              {kept.has(job.index) ? '[x]' : '[ ]'} {i + 1}. {job.name || job.summary}
            </Text>
          </Text>
        )
      })}
      {fit.jobEnd < jobs.length ? (
        <Text color={t.color.muted}>{T.prompt.approval.schedule.jobsBelow(jobs.length - fit.jobEnd)}</Text>
      ) : null}
      <Text color={kept.size ? t.color.muted : t.color.warn}>
        {kept.size ? T.prompt.approval.schedule.batchCount(kept.size, jobs.length) : T.prompt.approval.schedule.batchNone}
      </Text>
    </Box>
  )
}

function approvalHint(T: ReturnType<typeof useT>, telling: boolean, jobCount: number, optCount: number) {
  if (telling) {
    return T.prompt.approval.tellHint
  }

  return jobCount
    ? T.prompt.approval.schedule.batchHint(Math.min(9, jobCount))
    : `↑/↓ select · Enter confirm · 1-${optCount} quick pick · Esc/Ctrl+C deny`
}

/** Keys that start a message over a job suggestion: any text but a lone digit or `v`, which answer and page it. */
export const startsMessage = (ch: string, paged: boolean): boolean =>
  /[^\s\p{Cc}]/u.test(ch) && (ch.length > 1 || !(/\d/.test(ch) || (paged && /v/i.test(ch))))

// An Enter this soon after a message was sent past the card is a second press of the one that sent it.
const REPEAT_ENTER_MS = 1000

export function ApprovalPrompt({ cols = 80, onChoice, onTell, onType, req, t }: ApprovalPromptProps) {
  const T = useT()
  const jobs = req.jobs ?? []
  // The cursor starts on the first choice; on a batched card the job rows sit above it.
  const [sel, setSel] = useState(jobs.length)
  // The cursor as the last key left it: keys that share a read arrive before the render that `sel` waits for.
  const cursor = useRef(sel)
  const [page, setPage] = useState(0)
  const [telling, setTelling] = useState(false)
  const [instruction, setInstruction] = useState('')
  const [kept, setKept] = useState<ReadonlySet<number>>(() => new Set(jobs.map(j => j.index)))
  const opts = approvalRows(req)
  const writing = useStore($writingPastCard)
  const wroteAt = useRef(-REPEAT_ENTER_MS)
  // Keys that share a read with the first typed one arrive here before the composer takes the keyboard.
  const passing = useRef(false)
  // Text typed at a required card since the cursor was last moved; it put the cursor on Deny.
  const typed = useRef(false)
  const termRows = useStdout().stdout?.rows ?? 24
  // Mounted once per request (keyed by requestId in appOverlays), so a queued approval replacing
  // this one starts its own grace window and its own first-choice selection.
  const [shownAt] = useState(() => Date.now())

  const moveTo = (row: number) => {
    cursor.current = row
    setSel(row)
  }

  useEffect(() => {
    setPage(0)
    typed.current = false
    moveTo(req.jobs?.length ?? 0)
    setKept(new Set(req.jobs?.map(j => j.index)))
  }, [req])

  useEffect(() => {
    passing.current = false

    return writing ? () => void (wroteAt.current = performance.now()) : undefined
  }, [writing])

  const toggle = (index: number) =>
    setKept(prev => {
      const next = new Set(prev)

      next.has(index) ? next.delete(index) : next.add(index)

      return next
    })

  /** Text answers nothing here, but whoever types "no" and presses Enter must not run the command (#164738). */
  const takesText = (ch: string, key: ApprovalKey & { ctrl: boolean; meta: boolean }, ageMs: number): boolean => {
    const deny = opts.indexOf('deny')

    if (!req.optional && !key.ctrl && !key.meta && !key.escape && deny >= 0 && startsMessage(ch, true)) {
      typed.current = true
      moveTo(jobs.length + deny)

      return true
    }

    // The end of a message that was being typed as the card appeared: it answers neither way.
    return Boolean(key.return) && typed.current && ageMs < APPROVAL_KEY_GRACE_MS
  }

  const choose = (choice: ApprovalChoice) => {
    const include = approvalInclude(req.jobs, kept, choice)

    // An allow that keeps no job answers Deny, so the agent hears a refusal rather than an allow that saved
    // nothing (the backend keeps none for an empty `include`, every job for an absent one).
    if (include?.length === 0) {
      return onChoice('deny')
    }

    return include ? onChoice(choice, include) : onChoice(choice)
  }

  useInput((ch, key) => {
    if (telling) {
      // The command stays held while the user types; Esc returns to the choices without answering.
      if (key.escape) {
        setTelling(false)
      }

      return
    }

    if (req.optional) {
      if (key.return && (passing.current || performance.now() - wroteAt.current < REPEAT_ENTER_MS)) {
        return
      }

      if (!key.ctrl && !key.meta && !key.escape && (passing.current || startsMessage(ch, pages > 1))) {
        passing.current = true

        return onType?.(ch)
      }
    }

    const ageMs = Date.now() - shownAt

    if (takesText(ch, key, ageMs)) {
      return
    }

    const action = jobs.length
      ? batchApprovalAction(ch, key, cursor.current, jobs.length, opts, ageMs)
      : approvalAction(ch, key, cursor.current, opts, ageMs)

    if (action.kind === 'toggle') {
      toggle(jobs[action.job]!.index)
    } else if (action.kind === 'choose' && action.choice === 'tell') {
      moveTo(jobs.length + opts.indexOf('tell'))
      setTelling(true)
    } else if (action.kind === 'choose') {
      choose(action.choice)
    } else if (action.kind === 'move') {
      typed.current = false
      moveTo(cursor.current + action.delta)
      setPage(0) // a job's own text starts at its top
    } else if (action.kind === 'page') {
      setPage(p => p + 1)
    }
  }, { isActive: !writing })

  // Wrap long single-line commands to the panel width instead of clipping the
  // tail (mirrors the CLI approval panel fix — the full command must be
  // reviewable before approving). Border + paddingX + inner padding ≈ 8 cols.
  const innerWidth = Math.max(20, cols - 8)

  const card = approvalCard(req)
  const hint = approvalHint(T, telling, jobs.length, opts.length)

  const fit = jobs.length
    ? batchApprovalLayout(termRows, jobs.length, opts.length, sel, Math.ceil(hint.length / Math.max(1, cols - 4)))
    : null

  // On a job row the body is that job's whole text (the row itself is cut to one line); elsewhere the card's.
  const selectedJob = sel < jobs.length ? jobs[sel] : undefined
  const bodyText = selectedJob ? `${sel + 1}. ${selectedJob.summary || selectedJob.name}` : card.body

  const rawLines = bodyText
    .split('\n')
    .flatMap(line => wrapAnsi(line, innerWidth, { hard: true, trim: false }).split('\n'))

  const { end, pages, start } = commandPage(rawLines.length, page, fit?.bodyLines ?? CMD_PREVIEW_LINES)
  const shown = rawLines.slice(start, end)
  const pager = end < rawLines.length ? T.prompt.approval.pageMore : T.prompt.approval.pageEnd

  return (
    <Box borderColor={t.color.warn} borderStyle="double" flexDirection="column" paddingX={1}>
      <Text bold color={t.color.warn}>
        {card.title}
      </Text>

      <Box flexDirection="column" paddingLeft={1}>
        {shown.map((line, i) => (
          <Text color={t.color.text} key={i} wrap="truncate-end">
            {line || ' '}
          </Text>
        ))}

        {pages > 1 ? <Text color={t.color.warn}>{pager(start + 1, end, rawLines.length)}</Text> : null}
      </Box>

      {req.why ? (
        <Box paddingLeft={1}>
          <Text color={t.color.muted} wrap="wrap">
            {req.why}
          </Text>
        </Box>
      ) : null}

      {fit ? <BatchJobRows fit={fit} jobs={jobs} kept={kept} sel={sel} t={t} /> : null}

      <Text />

      {opts.map((o, i) => (
        <Text key={o}>
          <Text color={t.color.muted} {...chipRowProps(t, sel === jobs.length + i)}>
            {sel === jobs.length + i ? '▸ ' : '  '}
            {jobs.length ? '' : `${i + 1}. `}
            {card.labels[o]}
          </Text>
        </Text>
      ))}

      {telling ? (
        <Box paddingLeft={2}>
          <Text color={t.color.label}>{'> '}</Text>
          <TextInput
            color={t.color.text}
            columns={Math.max(20, cols - 10)}
            onChange={setInstruction}
            onSubmit={value => (value.trim() ? onTell(value.trim()) : setTelling(false))}
            value={instruction}
          />
        </Box>
      ) : null}

      {writing ? null : <Text color={t.color.muted}>{hint}</Text>}
    </Box>
  )
}

/** Rows outside the clarify panel's own lines: the prompt cell's padding and the status/composer rows. */
const CLARIFY_OUTER_ROWS = 7

/** Terminal rows `text` takes once wrapped to `width` columns, the way Ink lays it out. */
const wrappedRows = (text: string, width: number) =>
  text
    .split('\n')
    .reduce((n, line) => n + wrapAnsi(line, Math.max(1, width), { hard: true, trim: false }).split('\n').length, 0)

/** Alt+PgDn is 1, Alt+PgUp is -1, any other key 0. */
const questionPageStep = (key: { meta: boolean; pageDown: boolean; pageUp: boolean }) =>
  key.meta ? Number(key.pageDown) - Number(key.pageUp) : 0

export function ClarifyPrompt({ cols = 80, onCancel, onQuestionAnswer, req, t }: ClarifyPromptProps) {
  const T = useT()
  const termRows = useStdout().stdout?.rows ?? 24
  const [qPage, setQPage] = useState(0)
  const [sel, setSel] = useState(0)
  const [custom, setCustom] = useState('')
  const [typing, setTyping] = useState(false)
  const [picked, setPicked] = useState<string[]>([])
  const questions = req.questions

  // ── Batch (A-compact) state: status list + one expanded active question.
  // `active` walks the QUESTION list (Tab/Shift-Tab cycle it, any order);
  // `sel` is reused as the cursor within the active question's choice rows.
  const answers = req.answers ?? {}
  const firstUnanswered = questions.findIndex(q => answers[q.qid] === undefined)
  const [active, setActive] = useState(Math.max(0, firstUnanswered))

  const moveActive = (delta: number) => {
    const next = (active + delta + questions.length) % questions.length
    const question = questions[next]

    // Re-visit restore, same model as the CLI panel: a choice answer puts
    // the cursor back on its row; a typed answer lands on Other with the
    // text staged so Enter edits it instead of retyping.
    const restored = clarifyRevisitState(
      question?.choices ?? [],
      question ? answers[question.qid] : undefined,
      question?.multiSelect
    )

    setActive(next)
    setQPage(0)
    setSel(restored.sel)
    setCustom(restored.custom)
    setTyping(false)
    setPicked(restored.picked)
  }

  // After a lock the overlay is re-patched with the new answers map — jump
  // the cursor to the next unanswered question (stay put when editing).
  useEffect(() => {
    const current = questions[active]

    if (current && answers[current.qid] === undefined) {
      return
    }

    const next = questions.findIndex(q => answers[q.qid] === undefined)

    if (next >= 0) {
      setActive(next)
      setQPage(0)
      setSel(0)
      setCustom('')
      setTyping(false)
      setPicked([])
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by the answers map only
  }, [req.answers])

  const activeQuestion = questions[active]
  const activeChoices = activeQuestion?.choices ?? []
  const multi = activeQuestion?.multiSelect ?? false
  const answeredCount = questions.filter(q => answers[q.qid] !== undefined).length
  const remainingCount = questions.length - answeredCount

  const enterAction = remainingCount === 1 ? T.prompt.clarify.confirmAndContinue : T.prompt.clarify.lockAnswer

  const hint = typing
    ? T.prompt.clarify.typingHint(enterAction)
    : multi
      ? `${T.prompt.clarify.toggle} · ${T.prompt.clarify.hint(enterAction)}`
      : T.prompt.clarify.hint(enterAction)

  const footer = `${answeredCount}/${questions.length} answered · ${hint}`

  // The active question is wrapped to the panel and paged when it is taller than the room the
  // terminal leaves once everything else in the panel is drawn at its wrapped height: header, the
  // other questions (one line each until Tab selects them), saved answers, choices, page line, footer.
  const rowWidth = Math.max(20, cols - 4)

  const questionLines = clarifyMarkdown(activeQuestion?.question ?? '', t.color.accent)
    .split('\n')
    .flatMap(line => wrapAnsi(line, Math.max(20, cols - 6), { hard: true, trim: false }).split('\n'))

  const choiceRows = [...activeChoices.map(c => clarifyMarkdown(c, t.color.accent)), T.prompt.clarify.other]

  const choiceLabels =
    typing || activeChoices.length === 0
      ? [`> ${custom}`]
      : choiceRows.map((c, ci) => `▸ ${multi ? '[ ] ' : ''}${ci + 1}. ${c}`)

  const savedAnswerRows = questions.reduce((n, q) => {
    const answer = answers[q.qid]

    return answer === undefined
      ? n
      : n + wrappedRows(answer ? clarifyAnswerText(answer, q.multiSelect) : T.prompt.clarify.skipped, rowWidth)
  }, 0)

  const otherRows =
    2 +
    (questions.length - 1) +
    savedAnswerRows +
    choiceLabels.reduce((n, label) => n + wrappedRows(label, rowWidth), 0) +
    wrappedRows(footer, Math.max(20, cols - 2))

  const pageSize = Math.max(3, termRows - otherRows - CLARIFY_OUTER_ROWS)
  const qPages = Math.max(1, Math.ceil(questionLines.length / pageSize))
  // A resize or entering Other changes the page size: keep the page index inside the new range.
  const qPageNow = Math.min(qPage, qPages - 1)
  const { end: qEnd, start: qStart } = commandPage(questionLines.length, qPageNow, pageSize)
  // `v` is a letter of the answer wherever one is typed.
  const letterKey = typing || activeChoices.length === 0 ? '' : 'v / '

  // The global handlers leave Alt+PgUp/PgDn to this prompt only while it has pages to turn.
  useEffect(() => {
    $clarifyPages.set(qPages)

    return () => $clarifyPages.set(1)
  }, [qPages])

  const lockActive = (value: string) => {
    if (activeQuestion) {
      onQuestionAnswer(activeQuestion.qid, value)
      setSel(0)
      setCustom('')
      setTyping(false)
      setPicked([])
    }
  }

  const lockPicked = (extra: string[]) => {
    const values = [...picked, ...extra.map(v => v.trim()).filter(Boolean)]

    lockActive(values.length ? JSON.stringify(values) : '')
  }

  const togglePick = (choice: string) =>
    setPicked(current => (current.includes(choice) ? current.filter(v => v !== choice) : [...current, choice]))

  // Alt+PgUp/PgDn page the active question in every mode (plain PgUp/PgDn keep scrolling the
  // transcript behind the prompt); `v` steps through the pages like the approval prompt while
  // choosing, wrapping back to the top.
  useInput((ch, key) => {
    const step = questionPageStep(key)

    if (step) {
      setQPage(p => Math.max(0, Math.min(qPages - 1, Math.min(p, qPages - 1) + step)))
    } else if (ch === 'v' && !key.ctrl && !key.meta && !typing && activeChoices.length) {
      setQPage(p => (Math.min(p, qPages - 1) + 1) % qPages)
    }
  })

  useInput((ch, key) => {
    if (key.escape) {
      if (typing) {
        setTyping(false)

        return
      }

      onCancel()

      return
    }

    if (typing) {
      return
    }

    // Tab / Shift-Tab cycle the active question (with wrap) — the
    // selected question is always the expanded one, like the CLI panel.
    if (key.tab) {
      moveActive(key.shift ? -1 : 1)

      return
    }

    if (!activeQuestion) {
      return
    }

    if (activeChoices.length === 0) {
      // Open-ended question: any keypress but the pager's starts typing (TextInput below).
      setTyping(!questionPageStep(key))

      return
    }

    if (key.upArrow && sel > 0) {
      setSel(s => s - 1)
    }

    if (key.downArrow && sel < activeChoices.length) {
      setSel(s => s + 1)
    }

    if (key.return) {
      if (sel === activeChoices.length) {
        setTyping(true)
      } else if (multi) {
        lockPicked(picked.length ? [] : [activeChoices[sel]!])
      } else if (activeChoices[sel]) {
        lockActive(activeChoices[sel]!)
      }

      return
    }

    if (multi && ch === ' ' && sel < activeChoices.length) {
      togglePick(activeChoices[sel]!)

      return
    }

    const n = parseInt(ch)

    if (n >= 1 && n <= activeChoices.length) {
      if (multi) {
        togglePick(activeChoices[n - 1]!)
      } else {
        lockActive(activeChoices[n - 1]!)
      }
    }
  })

  return (
    <Box flexDirection="column">
      <Text bold>
        <Text color={t.color.accent}>ask</Text>
        <Text color={t.color.text}>
          {' '}
          {questions.length === 1
            ? T.session.main.clarifyQuestionsOne('1')
            : T.session.main.clarifyQuestionsOther(String(questions.length))}
        </Text>
      </Text>

      {questions.map((q, i) => {
        const answer = answers[q.qid]
        const isActive = i === active
        const marker = answer !== undefined ? '✓' : isActive ? '▸' : '·'

        return (
          <Box flexDirection="column" key={q.qid}>
            {isActive ? (
              <>
                {questionLines.slice(qStart, qEnd).map((line, li) => (
                  <Text bold color={t.color.text} key={li} wrap="truncate-end">
                    {li === 0 ? `${marker} ` : '  '}
                    <Ansi>{line || ' '}</Ansi>
                  </Text>
                ))}

                {qPages > 1 ? (
                  <Text color={t.color.warn}>{T.prompt.clarify.page(qStart + 1, qEnd, questionLines.length, letterKey)}</Text>
                ) : null}
              </>
            ) : (
              <Text color={t.color.muted} wrap="truncate-end">
                {marker} <Ansi>{clarifyMarkdown(q.question, t.color.accent).split('\n')[0]}</Ansi>
              </Text>
            )}

            {answer !== undefined ? (
              // The locked answer on its own line, in the ok color, so the
              // current answers stay readable while Tab walks the list.
              <Box paddingLeft={2}>
                <Text color={answer ? t.color.ok : t.color.muted} italic={!answer}>
                  {answer ? clarifyAnswerText(answer, q.multiSelect) : T.prompt.clarify.skipped}
                </Text>
              </Box>
            ) : null}

            {isActive ? (
              typing || activeChoices.length === 0 ? (
                <Box paddingLeft={2}>
                  <Text color={t.color.label}>{'> '}</Text>
                  <TextInput
                    color={t.color.text}
                    columns={Math.max(20, cols - 8)}
                    onChange={setCustom}
                    onSubmit={value => (multi ? lockPicked([value]) : lockActive(value))}
                    value={custom}
                  />
                </Box>
              ) : (
                <Box flexDirection="column" paddingLeft={2}>
                  {choiceRows.map((c, ci) => (
                    <Text key={ci}>
                      <Text color={t.color.muted} {...chipRowProps(t, sel === ci)}>
                        {sel === ci ? '▸ ' : '  '}
                        {multi && ci < activeChoices.length ? (picked.includes(activeChoices[ci]!) ? '[x] ' : '[ ] ') : ''}
                        {ci + 1}. <Ansi>{c}</Ansi>
                      </Text>
                    </Text>
                  ))}
                </Box>
              )
            ) : null}
          </Box>
        )
      })}

      <Text color={t.color.muted}>{footer}</Text>
    </Box>
  )
}

export function ConfirmPrompt({ onCancel, onConfirm, req, t }: ConfirmPromptProps) {
  const T = useT()
  const [sel, setSel] = useState(0)

  useInput((ch, key) => {
    const lower = ch.toLowerCase()

    if (key.escape || (key.ctrl && lower === 'c') || lower === 'n') {
      return onCancel()
    }

    if (lower === 'y') {
      return onConfirm()
    }

    if (key.upArrow) {
      setSel(0)
    }

    if (key.downArrow) {
      setSel(1)
    }

    if (key.return) {
      sel === 0 ? onCancel() : onConfirm()
    }
  })

  const accent = req.danger ? t.color.error : t.color.warn

  const rows = [
    { color: t.color.text, label: req.cancelLabel ?? T.prompt.confirm.cancel },
    { color: req.danger ? t.color.error : t.color.text, label: req.confirmLabel ?? T.prompt.confirm.confirm }
  ]

  return (
    <Box borderColor={accent} borderStyle="double" flexDirection="column" paddingX={1}>
      <Text bold color={accent}>
        {req.danger ? '⚠' : '?'} {req.title}
      </Text>

      {req.detail ? (
        <Box paddingLeft={1}>
          <Text color={t.color.text} wrap="truncate-end">
            {req.detail}
          </Text>
        </Box>
      ) : null}

      <Text />

      {rows.map((row, i) => (
        <Text key={row.label}>
          <Text color={sel === i ? accent : t.color.muted}>{sel === i ? '▸ ' : '  '}</Text>
          <Text color={sel === i ? row.color : t.color.muted}>{row.label}</Text>
        </Text>
      ))}

      <Text color={t.color.muted}>{T.prompt.confirm.hint}</Text>
    </Box>
  )
}

interface ApprovalPromptProps {
  cols?: number
  /** `include`: the kept jobs (1-based) when a batched schedule card is allowed. */
  onChoice: (s: string, include?: number[]) => void
  onTell: (instruction: string) => void
  /** Text typed over a job suggestion, for the composer. */
  onType?: (text: string) => void
  req: ApprovalReq
  t: Theme
}

interface ClarifyPromptProps {
  cols?: number
  onCancel: () => void
  onQuestionAnswer: (qid: string, s: string) => void
  req: ClarifyReq
  t: Theme
}

interface ConfirmPromptProps {
  onCancel: () => void
  onConfirm: () => void
  req: ConfirmReq
  t: Theme
}
