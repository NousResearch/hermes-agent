/**
 * "Adjust" on a comment draft: try type, color and spacing (and plain text)
 * on the picked element before saving the comment. The guest owns the
 * override and its undo; this file owns the field state and turns it into
 * the before/after record the comment carries. Nothing is written to files.
 */

import { useCallback, useRef, useState } from 'react'

import type { useI18n } from '@/i18n'
import {
  ANNOTATE_PILL_ATTENTION,
  ANNOTATE_PILL_BG,
  ANNOTATE_PILL_FG,
  type AnnotateAdjustment,
  type AnnotateAdjustRequest,
  type AnnotateAdjustValues
} from '@/lib/preview-annotate'

import { applyAnnotateAdjust, type PreviewAnnotateGuest, readAnnotateAdjust } from './preview-annotate-host'

type WebCopy = ReturnType<typeof useI18n>['t']['preview']['web']

/** Field → label key. Order is the order the panel shows them. */
const ADJUST_FIELDS = [
  ['font-size', 'adjustFontSize'],
  ['font-weight', 'adjustFontWeight'],
  ['line-height', 'adjustLineHeight'],
  ['letter-spacing', 'adjustLetterSpacing'],
  ['color', 'adjustColor'],
  ['padding', 'adjustPadding'],
  ['margin', 'adjustMargin']
] as const satisfies readonly (readonly [string, keyof WebCopy])[]

export type AdjustStatus = 'idle' | 'rejected' | 'stale'

export interface PreviewAnnotateAdjustState {
  fields: Record<string, string>
  open: boolean
  original: AnnotateAdjustValues | null
  result: AnnotateAdjustment | null
  status: AdjustStatus
}

const closed: PreviewAnnotateAdjustState = { fields: {}, open: false, original: null, result: null, status: 'idle' }

function fieldsOf(values: AnnotateAdjustValues): Record<string, string> {
  return values.text === undefined ? { ...values.styles } : { ...values.styles, text: values.text }
}

/** Only what the user changed, so untouched properties keep coming from the page's own CSS. */
export function adjustRequest(original: AnnotateAdjustValues, fields: Record<string, string>): AnnotateAdjustRequest {
  const styles: Record<string, string> = {}

  for (const [name] of ADJUST_FIELDS) {
    const value = (fields[name] ?? '').trim()

    if (value && value !== original.styles[name]) {
      styles[name] = value
    }
  }

  const text = fields.text
  // Bound to the pick the fields were read from, so a late write cannot land on a newer pick.
  const pick = original.pick === undefined ? {} : { pick: original.pick }

  return original.text !== undefined && text !== undefined && text !== original.text
    ? { ...pick, styles, text }
    : { ...pick, styles }
}

export function usePreviewAnnotateAdjust(guest: () => null | PreviewAnnotateGuest) {
  const [state, setState] = useState<PreviewAnnotateAdjustState>(closed)
  const sequence = useRef(0)
  // What Save reads: the newest settled result and the guest call still in flight, if any.
  const latest = useRef<AnnotateAdjustment | null>(null)
  const pending = useRef<Promise<void>>(Promise.resolve())

  const reset = useCallback(() => {
    sequence.current += 1
    latest.current = null
    pending.current = Promise.resolve()
    setState(closed)
  }, [])

  /** The adjustment as of the user's last edit, waiting for that edit to reach the page first. */
  const settle = useCallback(async (): Promise<AnnotateAdjustment | null> => {
    for (let job = pending.current; ; job = pending.current) {
      await job

      if (job === pending.current) {
        return latest.current
      }
    }
  }, [])

  const toggle = useCallback(async () => {
    if (state.open) {
      setState(current => ({ ...current, open: false }))

      return
    }

    const target = guest()
    const ticket = sequence.current
    const original = state.original ?? (target ? await readAnnotateAdjust(target).catch(() => null) : null)

    // Cancel or a new pick while the read was out: that reply belongs to a draft that is gone.
    if (ticket !== sequence.current) {
      return
    }

    setState(current =>
      original
        ? { ...current, fields: current.original ? current.fields : fieldsOf(original), open: true, original }
        : { ...current, open: true, status: 'stale' }
    )
  }, [guest, state.open, state.original])

  const change = useCallback(
    async (name: string, value: string) => {
      const original = state.original
      const target = guest()
      const fields = { ...state.fields, [name]: value }
      setState(current => ({ ...current, fields }))

      if (!original || !target) {
        return
      }

      const ticket = ++sequence.current

      const job = (async () => {
        const result = await applyAnnotateAdjust(target, adjustRequest(original, fields)).catch(() => null)

        if (ticket !== sequence.current || !result) {
          return
        }

        if (result.ok) {
          const tried = { after: result.after, before: result.before }
          latest.current = tried
          setState(current => ({ ...current, result: tried, status: 'idle' }))

          return
        }

        if (result.reason === 'rejected') {
          setState(current => ({ ...current, status: 'rejected' }))

          return
        }

        // The page replaced the element: keep what was tried, marked, and touch nothing else.
        const marked = latest.current && { ...latest.current, stale: true }
        latest.current = marked
        setState(current => ({ ...current, result: marked, status: 'stale' }))
      })()

      pending.current = job
      await job
    },
    [guest, state.fields, state.original]
  )

  const restore = useCallback(async () => {
    const original = state.original
    const target = guest()

    if (!original || !target) {
      return
    }

    setState(current => ({ ...current, fields: fieldsOf(original) }))
    const ticket = ++sequence.current

    const job = (async () => {
      const result = await applyAnnotateAdjust(target, adjustRequest(original, fieldsOf(original))).catch(() => null)

      if (ticket === sequence.current && result) {
        latest.current = null
        setState(current => ({ ...current, result: null, status: result.ok ? 'idle' : 'stale' }))
      }
    })()

    pending.current = job
    await job
  }, [guest, state.original])

  return { change, reset, restore, settle, state, toggle }
}

interface PreviewAnnotateAdjustPanelProps {
  copy: WebCopy
  onChange: (name: string, value: string) => void
  onReset: () => void
  state: PreviewAnnotateAdjustState
}

const fieldClass =
  'h-7 min-w-0 rounded-md border border-white/10 bg-white/5 px-2 text-[0.75rem] text-white outline-none focus:border-white/35'

function statusLine(copy: WebCopy, status: AdjustStatus): string {
  return status === 'stale' ? copy.adjustStale : status === 'rejected' ? copy.adjustRejected : copy.adjustHint
}

export function PreviewAnnotateAdjustPanel({ copy, onChange, onReset, state }: PreviewAnnotateAdjustPanelProps) {
  const disabled = !state.original || state.status === 'stale'

  return (
    <div
      className="mt-2 grid gap-2 rounded-2xl p-3"
      data-annotate-adjust={state.status}
      style={{
        background: ANNOTATE_PILL_BG,
        boxShadow: '0 10px 28px rgba(0, 0, 0, 0.32), 0 0 0 1px rgba(255, 255, 255, 0.08)',
        color: ANNOTATE_PILL_FG
      }}
    >
      {state.fields.text !== undefined ? (
        <label className="grid gap-1 text-[0.6875rem] text-white/60">
          {copy.adjustText}
          <input
            className={fieldClass}
            disabled={disabled}
            onChange={event => onChange('text', event.target.value)}
            value={state.fields.text}
          />
        </label>
      ) : null}
      <div className="grid grid-cols-2 gap-2">
        {ADJUST_FIELDS.map(([name, label]) => (
          <label className="grid gap-1 text-[0.6875rem] text-white/60" key={name}>
            {copy[label]}
            <input
              className={fieldClass}
              data-adjust-field={name}
              disabled={disabled}
              onChange={event => onChange(name, event.target.value)}
              spellCheck={false}
              value={state.fields[name] ?? ''}
            />
          </label>
        ))}
      </div>
      <div className="flex items-center justify-between gap-2">
        <p
          className={state.status === 'idle' ? 'text-[0.6875rem] text-white/50' : 'text-[0.6875rem]'}
          role={state.status === 'idle' ? undefined : 'status'}
          style={state.status === 'idle' ? undefined : { color: ANNOTATE_PILL_ATTENTION }}
        >
          {statusLine(copy, state.status)}
        </p>
        <button
          className="shrink-0 rounded-md px-2 py-1 text-[0.6875rem] text-white/75 hover:bg-white/10 hover:text-white disabled:opacity-40"
          disabled={disabled || !state.result}
          onClick={onReset}
          type="button"
        >
          {copy.adjustReset}
        </button>
      </div>
    </div>
  )
}
