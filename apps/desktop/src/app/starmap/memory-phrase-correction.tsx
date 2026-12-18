import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { correctLearningNode, type MemorySourceOwner } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'

type SourceCopy = Translations['memorySource']

/** Where each copy of `phrase` starts in `text`, overlapping ones included. */
export function phraseOccurrences(text: string, phrase: string): number[] {
  const starts: number[] = []

  for (let i = phrase ? text.indexOf(phrase) : -1; i >= 0; i = text.indexOf(phrase, i + 1)) {
    starts.push(i)
  }

  return starts
}

/** The selected range inside `el`'s single text node, or null when the selection is elsewhere. */
function selectionIn(el: HTMLElement | null): { end: number; start: number } | null {
  const sel = typeof window === 'undefined' ? null : window.getSelection()
  const text = el?.firstChild

  if (!sel || sel.rangeCount === 0 || sel.isCollapsed || !text) {
    return null
  }

  const range = sel.getRangeAt(0)

  if (range.startContainer !== text || range.endContainer !== text) {
    return null
  }

  return range.endOffset > range.startOffset ? { end: range.endOffset, start: range.startOffset } : null
}

/** The backend's own reason from a refused request (`… 409: {"detail":"…"}`), else the raw error. */
function refusalReason(err: unknown): string {
  const message = err instanceof Error ? err.message : String(err)
  const json = message.slice(message.indexOf('{'))

  try {
    const detail = (JSON.parse(json) as { detail?: unknown }).detail

    return typeof detail === 'string' ? detail : message
  } catch {
    return message
  }
}

interface Draft {
  replacement: string
  selected: string
  /** null until the user picks which copy of a repeated phrase they meant. */
  start: null | number
}

interface MemoryPhraseCorrectionProps {
  content: string
  nodeId: string
  /** False once the window talks to another backend: the correction must not be sent then. */
  ownerCurrent: () => boolean
  onCorrected: (next: { content: string; nodeId: string }) => void
  onOwnerMoved: () => void
  owner: MemorySourceOwner
}

function Highlighted({ at, className, length, text }: { at: number; className: string; length: number; text: string }) {
  return (
    <span className="whitespace-pre-wrap [overflow-wrap:anywhere]">
      {text.slice(0, at)}
      <mark className={className}>{text.slice(at, at + length)}</mark>
      {text.slice(at + length)}
    </span>
  )
}

function snippet(text: string, at: number, length: number): string {
  const before = text.slice(Math.max(0, at - 24), at)
  const after = text.slice(at + length, at + length + 24)

  return `${at > 24 ? '…' : ''}${before}[${text.slice(at, at + length)}]${after}${at + length + 24 < text.length ? '…' : ''}`
}

function OccurrencePicker({
  copy,
  draft,
  onPick,
  starts,
  text
}: {
  copy: SourceCopy
  draft: Draft
  onPick: (start: number) => void
  starts: number[]
  text: string
}) {
  return (
    <fieldset className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-1">
      <legend className="mb-1 text-xs text-muted-foreground">{copy.correctRepeated(starts.length)}</legend>
      {starts.map((start, i) => (
        <label className="flex min-w-0 items-start gap-2 text-xs" key={start}>
          <input
            checked={draft.start === start}
            className="mt-0.5"
            name="memory-phrase-occurrence"
            onChange={() => onPick(start)}
            type="radio"
          />
          <span className="min-w-0 [overflow-wrap:anywhere]">
            {copy.correctOccurrence(i + 1)} · {snippet(text, start, draft.selected.length)}
          </span>
        </label>
      ))}
    </fieldset>
  )
}

/** Select a phrase in the saved memory, preview the corrected text, then save only that phrase.
 *  The original chat and files are never touched: this edits the saved memory alone. */
export function MemoryPhraseCorrection({
  content,
  nodeId,
  onCorrected,
  onOwnerMoved,
  owner,
  ownerCurrent
}: MemoryPhraseCorrectionProps) {
  const { t } = useI18n()
  const copy = t.memorySource
  const textRef = useRef<HTMLParagraphElement>(null)
  const [hasSelection, setHasSelection] = useState(false)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const [saved, setSaved] = useState(false)

  useEffect(() => {
    const onChange = () => setHasSelection(Boolean(selectionIn(textRef.current)))
    document.addEventListener('selectionchange', onChange)

    return () => document.removeEventListener('selectionchange', onChange)
  }, [])

  const startCorrection = () => {
    const range = selectionIn(textRef.current)

    if (!range) {
      return
    }

    const selected = content.slice(range.start, range.end)
    // A repeated phrase is not resolved by guessing: the selection says which copy, and the
    // picker below shows every copy so the user can see (and change) the one being corrected.
    setDraft({ replacement: selected, selected, start: range.start })
    setError(null)
    setSaved(false)
  }

  const save = async () => {
    if (!draft || draft.start === null) {
      return
    }

    if (!ownerCurrent()) {
      onOwnerMoved()

      return
    }

    setSaving(true)
    setError(null)

    try {
      const res = await correctLearningNode(
        nodeId,
        { entry: content, replacement: draft.replacement, selected: draft.selected, start: draft.start },
        owner
      )

      if (!ownerCurrent()) {
        onOwnerMoved()

        return
      }

      setDraft(null)
      setSaved(true)
      onCorrected({ content: res.content, nodeId: res.id })
    } catch (err) {
      setError(`${copy.correctRefused} ${refusalReason(err)}`)
    } finally {
      setSaving(false)
    }
  }

  const starts = draft ? phraseOccurrences(content, draft.selected) : []
  const at = draft?.start ?? null

  const unchanged = !draft || !draft.replacement.trim() || draft.replacement === draft.selected || at === null || saving

  return (
    <section className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2 border-t border-border/60 pt-3">
      <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">{copy.savedText}</div>
      <p
        className="select-text whitespace-pre-wrap rounded-md border border-border/60 px-3 py-2 text-sm [overflow-wrap:anywhere]"
        data-memory-text
        ref={textRef}
      >
        {content}
      </p>
      {draft ? (
        <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2">
          {starts.length > 1 ? (
            <OccurrencePicker
              copy={copy}
              draft={draft}
              onPick={start => setDraft({ ...draft, start })}
              starts={starts}
              text={content}
            />
          ) : null}
          <label className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-1 text-xs text-muted-foreground">
            {copy.correctReplaceWith(draft.selected)}
            <Input
              aria-label={copy.correctReplacementLabel}
              autoFocus
              onChange={e => setDraft({ ...draft, replacement: e.target.value })}
              value={draft.replacement}
            />
          </label>
          {at !== null ? (
            <div
              aria-label={copy.correctPreview}
              className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-1 text-sm"
              role="group"
            >
              <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">{copy.correctPreview}</div>
              <Highlighted
                at={at}
                className="bg-destructive/20 line-through"
                length={draft.selected.length}
                text={content}
              />
              <Highlighted
                at={at}
                className="bg-emerald-500/20"
                length={draft.replacement.length}
                text={content.slice(0, at) + draft.replacement + content.slice(at + draft.selected.length)}
              />
              <p className="text-xs text-muted-foreground">{copy.correctNote}</p>
            </div>
          ) : null}
          <div className="flex justify-end gap-2">
            <Button disabled={saving} onClick={() => setDraft(null)} size="sm" variant="ghost">
              {copy.correctCancel}
            </Button>
            <Button disabled={unchanged} onClick={() => void save()} size="sm">
              {copy.correctSave}
            </Button>
          </div>
        </div>
      ) : (
        <div className="flex min-w-0 items-center justify-between gap-2">
          <p className="min-w-0 text-xs text-muted-foreground">{saved ? copy.correctSaved : copy.correctHint}</p>
          <Button
            className="shrink-0"
            disabled={!hasSelection}
            onClick={startCorrection}
            // Pressing the button must not clear the selection it acts on.
            onMouseDown={e => e.preventDefault()}
            size="sm"
            variant="outline"
          >
            {copy.correctSelection}
          </Button>
        </div>
      )}
      {error ? (
        <p className="text-xs text-destructive" role="alert">
          {error}
        </p>
      ) : null}
    </section>
  )
}
