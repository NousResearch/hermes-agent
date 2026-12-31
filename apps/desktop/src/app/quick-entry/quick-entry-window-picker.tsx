import { useEffect, useMemo, useRef, useState } from 'react'

import { type Translations, useI18n } from '@/i18n'
import { isImeComposing, isSubmitEnter } from '@/lib/ime'
import type { QuickEntryWindowAttachment } from '@/store/quick-entry'

import type { QuickEntryWindowChoice } from '../../../electron/quick-entry-window-picker'

export const QUICK_ENTRY_SMALL_BUTTON_STYLE = {
  background: 'transparent',
  border: '1px solid var(--ui-stroke-secondary, rgba(127,127,127,0.35))',
  borderRadius: 6,
  color: 'var(--foreground, #eee)',
  cursor: 'pointer',
  flexShrink: 0,
  fontSize: 11,
  padding: '2px 6px'
}

type CopyKey = keyof Translations['settings']['quickEntry']

const LIST_FAILURE_COPY = new Map<string, CopyKey>([
  ['owner-unavailable', 'windowOwnerUnavailable'],
  ['screen-permission', 'windowPermission'],
  ['x11-frame-unavailable', 'windowX11FrameUnavailable'],
  ['x11-unavailable', 'windowX11Unavailable']
])

const CAPTURE_FAILURE_COPY = {
  expired: 'windowExpired',
  'screen-permission': 'windowPermission',
  unavailable: 'windowCaptureFailed'
} as const

/** Case-insensitive match on the window title or its app. */
export function filterWindowChoices(choices: QuickEntryWindowChoice[], query: string): QuickEntryWindowChoice[] {
  const needle = query.trim().toLowerCase()

  return needle
    ? choices.filter(c => c.title.toLowerCase().includes(needle) || c.app.toLowerCase().includes(needle))
    : choices
}

/**
 * Find another app's window by name and capture exactly that one. Lists are
 * read fresh each time the picker opens and never leave this device; the pick
 * becomes a reviewed preview chip, and nothing is sent until the user submits.
 */
export function QuickEntryWindowPicker({
  onCancel,
  onPicked
}: {
  onCancel: () => void
  onPicked: (attachment: QuickEntryWindowAttachment) => void
}) {
  const copy = useI18n().t.settings.quickEntry
  const searchRef = useRef<HTMLInputElement>(null)
  const [choices, setChoices] = useState<QuickEntryWindowChoice[] | null>(null)
  const [error, setError] = useState<CopyKey | null>(null)
  const [query, setQuery] = useState('')
  const cancelled = useRef(false)
  const [revision, refresh] = useState(0)
  const [busy, setBusy] = useState(false)
  const matches = useMemo(() => filterWindowChoices(choices ?? [], query), [choices, query])

  useEffect(() => {
    let live = true
    searchRef.current?.focus()
    void window.hermesDesktop?.quickEntry
      ?.listWindows()
      .then(result => {
        if (live) {
          setChoices(result.ok ? result.windows : [])
          if (!result.ok) {
            setError(LIST_FAILURE_COPY.get(result.reason) ?? 'windowListFailed')
          }
        }
      })
      .catch(() => live && setError('windowListFailed'))

    return () => {
      live = false
    }
  }, [revision])

  const pick = async (choice: QuickEntryWindowChoice) => {
    if (busy) {
      return
    }

    setBusy(true)

    let result
    try {
      result = await window.hermesDesktop?.quickEntry?.captureWindow(choice.id)
    } catch {
      // IPC can reject after main has already consumed the list.
    } finally {
      setBusy(false)
    }

    if (cancelled.current || !searchRef.current) {
      if (result?.ok) {
        void window.hermesDesktop?.quickEntry?.releaseWindow(result.attachmentId)
      }

      return
    }

    if (result?.ok) {
      onPicked({ id: result.attachmentId, label: result.label, preview: result.preview })

      return
    }

    // Main retires sibling IDs before validation. Keep the notice across a successful reload.
    setError(CAPTURE_FAILURE_COPY[result?.reason ?? 'unavailable'])
    setChoices(null)
    refresh(value => value + 1)
  }

  return (
    <div
      data-slot="quick-entry-window-picker"
      onKeyDown={event => {
        if (event.key === 'Escape' && !isImeComposing(event)) {
          event.preventDefault()
          event.stopPropagation()
          cancelled.current = true
          onCancel()
        }
      }}
      style={{ display: 'flex', flexDirection: 'column', gap: 6 }}
    >
      <input
        aria-label={copy.windowSearch}
        onChange={event => setQuery(event.target.value)}
        onKeyDown={event => {
          if (isSubmitEnter(event) && matches[0]) {
            event.preventDefault()
            void pick(matches[0])
          }
        }}
        placeholder={copy.windowSearch}
        ref={searchRef}
        spellCheck={false}
        style={{
          background: 'transparent',
          border: 'none',
          color: 'var(--foreground, #eee)',
          fontFamily: 'inherit',
          fontSize: 14
        }}
        value={query}
      />
      <div role="listbox" style={{ display: 'flex', flexDirection: 'column', maxHeight: 78, overflowY: 'auto' }}>
        {matches.map(choice => (
          <button
            aria-disabled={busy}
            aria-selected={false}
            key={choice.id}
            onClick={() => void pick(choice)}
            role="option"
            style={{
              background: 'transparent',
              border: 'none',
              color: 'var(--foreground, #eee)',
              cursor: 'pointer',
              flexShrink: 0,
              fontSize: 12,
              overflow: 'hidden',
              padding: '3px 2px',
              textAlign: 'left',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap'
            }}
            type="button"
          >
            {choice.label}
          </button>
        ))}
        {choices && !matches.length && !error ? (
          <span style={{ color: 'var(--muted-foreground, #8a8a8a)', fontSize: 11 }}>{copy.windowNone}</span>
        ) : null}
      </div>
      {error ? (
        <div role="alert" style={{ color: 'var(--destructive, #ef4444)', fontSize: 11 }}>
          {copy[error]}
        </div>
      ) : null}
    </div>
  )
}
