import { type Translations, useI18n } from '@/i18n'
import type { ApprovalRequest } from '@/store/prompts'

// tools/cronjob_consent.py::approve_job_edit supplies one plain-text description.
// Only split known single-field edits. A second arrow, a deadline, a resume
// notice or an unfamiliar envelope must leave the entire card visible.
function readEdit(description: string, t: Translations) {
  if (description.length > 64_000 || /[\r\u202a-\u202e\u2066-\u2069]/u.test(description)) {
    return null
  }

  const copy = t.assistant.approval.schedule
  const fields = new Map([
    ['prompt', t.cron.promptLabel],
    ['schedule', copy.editSchedule],
    ['timezone', copy.editTimeZone],
    ['delivers to', t.cron.deliverLabel],
    ['model', t.cron.modelLabel]
  ])
  const header = /^Change "([^"\n]+)": ([a-z ]+): /.exec(description)
  const field = header && fields.get(header[2])

  if (!header || !field) {
    return null
  }

  const [change, reason, ...more] = description.slice(header[0].length).split('\nWhy: ')
  const request = reason && /^you said "([^\n]+)"$/.exec(reason)?.[1]

  if (more.length || (!request && reason !== 'Hermes suggested it; you did not ask for a job this turn')) {
    return null
  }

  const [pair, next, ...extra] = change.split('; next run ')

  if (extra.length || /; \d+ runs already done|\nAnswer before /.test(pair)) {
    return null
  }
  if (next !== undefined && !/^\S+ \S+ \d{2} \d{2}:\d{2} [\w+-]+$/.test(next)) {
    return null
  }

  const split = pair.indexOf(' -> ')

  if (split < 0 || split !== pair.lastIndexOf(' -> ')) {
    return null
  }

  const before = pair.slice(0, split)
  const after = pair.slice(split + 4)

  if (!before.trim() || !after.trim() || before.trim() === after.trim()) {
    return null
  }

  return { name: header[1], field, before, after, next, request }
}

// Fold only identical whole lines at the edges. Leave one line of context on
// each side, including for pure insertions or removals. Never normalize values.
function compareLines(before: string, after: string) {
  const left = before.split('\n')
  const right = after.split('\n')
  const limit = Math.min(left.length, right.length)
  let start = 0
  let end = 0

  while (start < limit && left[start] === right[start]) {
    start++
  }
  while (end < limit - start && left.at(-1 - end) === right.at(-1 - end)) {
    end++
  }

  function excerpt(lines: string[]) {
    const from = start > 2 ? start - 1 : 0
    const to = lines.length - (end > 2 ? end - 1 : 0)

    const visible = lines.slice(from, to).join('\n')

    return (from ? '…\n' : '') + visible + (to < lines.length ? '\n…' : '')
  }

  return [excerpt(left), excerpt(right)]
}

export function ScheduleDescription({ request }: { request: ApprovalRequest }) {
  const { t } = useI18n()
  const copy = t.assistant.approval.schedule
  const { description } = request
  const edit = request.kind === 'schedule_edit' ? readEdit(description, t) : null

  if (!edit) {
    return (
      <p
        className="m-0 min-w-0 whitespace-pre-wrap px-2.5 py-2 text-xs leading-relaxed text-(--ui-text-primary) [overflow-wrap:anywhere]"
        data-slot="tool-approval-target"
      >
        {description.trim()}
      </p>
    )
  }

  const [before, after] = compareLines(edit.before, edit.after)

  return (
    <div
      className="grid min-w-0 gap-2 px-2.5 py-2 text-sm leading-relaxed text-(--ui-text-primary) [overflow-wrap:anywhere]"
      data-slot="tool-approval-target"
    >
      <div className="font-medium">
        <bdi>{edit.name}</bdi> · {edit.field}
      </div>
      <dl className="m-0 grid min-w-0 gap-2">
        <div className="min-w-0 border-s-2 border-(--ui-stroke-secondary) ps-2">
          <dt className="text-xs font-medium text-(--ui-text-secondary)">{copy.editBefore}</dt>
          <dd className="m-0 whitespace-pre-wrap" dir="auto">
            {before}
          </dd>
        </div>
        <div className="min-w-0 border-s-2 border-(--ui-text-primary) ps-2">
          <dt className="text-xs font-medium">{copy.editAfter}</dt>
          <dd className="m-0 whitespace-pre-wrap" dir="auto">
            {after}
          </dd>
        </div>
      </dl>
      {edit.next && (
        <div>
          <span className="text-(--ui-text-secondary)">{copy.editNextRun}</span> <bdi>{edit.next}</bdi>
        </div>
      )}
      <div>
        {edit.request ? (
          <>
            <span className="text-(--ui-text-secondary)">{copy.editRequest}</span> <bdi>{edit.request}</bdi>
          </>
        ) : (
          copy.editSuggested
        )}
      </div>
      <details className="min-w-0">
        <summary className="cursor-pointer text-xs font-medium text-(--ui-text-secondary)">
          {copy.editFullRequest}
        </summary>
        <p className="mb-0 mt-2 whitespace-pre-wrap" dir="auto">
          {description}
        </p>
      </details>
    </div>
  )
}
