import { Box, Text, useInput, useStdout, wrapAnsi } from '@hermes/ink'
import { useEffect, useState } from 'react'

import { messages } from '../i18n/runtime.js'
import { useT } from '../i18n/useT.js'
import { clarifyAnswerText, clarifyRevisitState } from '../lib/text.js'
import type { Theme } from '../theme.js'
import type { ApprovalReq, ClarifyReq, ConfirmReq } from '../types.js'

import { chipRowProps } from './overlayPrimitives.js'
import { TextInput } from './textInput.js'

const APPROVAL_OPTS = ['once', 'session', 'always', 'deny'] as const
// The backend forbids a permanent allow for this prompt, so drop "always".
const APPROVAL_OPTS_NO_ALWAYS = APPROVAL_OPTS.filter(o => o !== 'always')
const APPROVAL_OPTS_SMART_DENY = ['once', 'deny'] as const

const approvalLabels = (): Record<ApprovalChoice, string> => {
  const p = messages().prompt.approval

  return { always: p.always, deny: p.deny, once: p.once, session: p.session, tell: p.tell }
}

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
 */
export function approvalAction(
  ch: string,
  key: ApprovalKey,
  sel: number,
  opts: readonly ApprovalChoice[] = APPROVAL_OPTS
): ApprovalAction {
  if (key.escape) {
    return { kind: 'choose', choice: 'deny' }
  }

  const n = parseInt(ch, 10)

  if (n >= 1 && n <= opts.length) {
    return { kind: 'choose', choice: opts[n - 1]! }
  }

  if (key.return) {
    return { kind: 'choose', choice: opts[sel]! }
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

export function ApprovalPrompt({ cols = 80, onChoice, onTell, req, t }: ApprovalPromptProps) {
  const T = useT()
  const [sel, setSel] = useState(0)
  const [page, setPage] = useState(0)
  const [telling, setTelling] = useState(false)
  const [instruction, setInstruction] = useState('')
  const opts = approvalRows(req)

  useEffect(() => setPage(0), [req])

  useInput((ch, key) => {
    if (telling) {
      // The command stays held while the user types; Esc returns to the choices without answering.
      if (key.escape) {
        setTelling(false)
      }

      return
    }

    const action = approvalAction(ch, key, sel, opts)

    if (action.kind === 'choose' && action.choice === 'tell') {
      setSel(opts.indexOf('tell'))
      setTelling(true)
    } else if (action.kind === 'choose') {
      onChoice(action.choice)
    } else if (action.kind === 'move') {
      setSel(s => s + action.delta)
    } else if (action.kind === 'page') {
      setPage(p => p + 1)
    }
  })

  // Wrap long single-line commands to the panel width instead of clipping the
  // tail (mirrors the CLI approval panel fix — the full command must be
  // reviewable before approving). Border + paddingX + inner padding ≈ 8 cols.
  const innerWidth = Math.max(20, cols - 8)

  const rawLines = req.command
    .split('\n')
    .flatMap(line => wrapAnsi(line, innerWidth, { hard: true, trim: false }).split('\n'))

  const { end, pages, start } = commandPage(rawLines.length, page)
  const shown = rawLines.slice(start, end)
  const pager = end < rawLines.length ? T.prompt.approval.pageMore : T.prompt.approval.pageEnd

  return (
    <Box borderColor={t.color.warn} borderStyle="double" flexDirection="column" paddingX={1}>
      <Text bold color={t.color.warn}>
        {T.prompt.approval.title} · {req.description}
      </Text>

      <Box flexDirection="column" paddingLeft={1}>
        {shown.map((line, i) => (
          <Text color={t.color.text} key={i} wrap="truncate-end">
            {line || ' '}
          </Text>
        ))}

        {pages > 1 ? <Text color={t.color.warn}>{pager(start + 1, end, rawLines.length)}</Text> : null}
      </Box>

      <Text />

      {opts.map((o, i) => (
        <Text key={o}>
          <Text color={t.color.muted} {...chipRowProps(t, sel === i)}>
            {sel === i ? '▸ ' : '  '}
            {i + 1}. {approvalLabels()[o]}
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

      <Text color={t.color.muted}>
        {telling
          ? T.prompt.approval.tellHint
          : `↑/↓ select · Enter confirm · 1-${opts.length} quick pick · Esc/Ctrl+C deny`}
      </Text>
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

  const questionLines = (activeQuestion?.question ?? '')
    .split('\n')
    .flatMap(line => wrapAnsi(line, Math.max(20, cols - 6), { hard: true, trim: false }).split('\n'))

  const choiceLabels =
    typing || activeChoices.length === 0
      ? [`> ${custom}`]
      : [...activeChoices, T.prompt.clarify.other].map((c, ci) => `▸ ${multi ? '[ ] ' : ''}${ci + 1}. ${c}`)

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
    const step = key.meta ? Number(key.pageDown) - Number(key.pageUp) : 0

    if (step) {
      setQPage(p => Math.max(0, Math.min(qPages - 1, Math.min(p, qPages - 1) + step)))
    } else if (ch === 'v' && !typing && activeChoices.length) {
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
      // Open-ended question: any keypress starts typing (TextInput below).
      setTyping(true)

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
                    {line || ' '}
                  </Text>
                ))}

                {qPages > 1 ? (
                  <Text color={t.color.warn}>{T.prompt.clarify.page(qStart + 1, qEnd, questionLines.length)}</Text>
                ) : null}
              </>
            ) : (
              <Text color={t.color.muted} wrap="truncate-end">
                {marker} {q.question.split('\n')[0]}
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
                  {[...activeChoices, T.prompt.clarify.other].map((c, ci) => (
                    <Text key={ci}>
                      <Text color={t.color.muted} {...chipRowProps(t, sel === ci)}>
                        {sel === ci ? '▸ ' : '  '}
                        {multi && ci < activeChoices.length ? (picked.includes(c) ? '[x] ' : '[ ] ') : ''}
                        {ci + 1}. {c}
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
  onChoice: (s: string) => void
  onTell: (instruction: string) => void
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
