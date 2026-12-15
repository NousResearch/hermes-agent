import { useCallback, useEffect, useRef, useState } from 'react'

import { I18nProvider, normalizeLocale, type Translations, useI18n } from '@/i18n'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { isImeComposing, isSubmitEnter } from '@/lib/ime'
import {
  initialQuickComposerState,
  isQuickEntryUnconfirmed,
  QUICK_TARGET_CURRENT,
  QUICK_TARGET_NEW,
  type QuickComposerEvent,
  quickComposerReducer,
  type QuickComposerState,
  quickEntryResultEvent,
  type QuickEntrySubmitResult,
  quickTargetAvailable
} from '@/store/quick-entry'

import { QUICK_ENTRY_SMALL_BUTTON_STYLE, QuickEntryWindowPicker } from './quick-entry-window-picker'

// Native select popups do not reliably inherit the closed control's colors.
// Paint both sides of the contrast pair on every option so Chromium cannot
// combine a dark-theme foreground with an OS-provided light popup surface.
const QUICK_TARGET_OPTION_STYLE = {
  backgroundColor: 'var(--ui-bg-elevated, var(--background))',
  color: 'var(--ui-text-primary, var(--foreground))'
}

/**
 * The Quick Entry composer — the whole renderer surface of the global-hotkey
 * mini window. Deliberately one input plus a session-target picker and nothing
 * else: this is a capture surface, not a second chat.
 *
 * All behavior rides `quickComposerReducer` (pure, unit-tested): submit sends
 * the trimmed text + target through the shell and asks to hide; an empty submit
 * does neither so a stray Enter can't make the window vanish; Escape and losing
 * focus dismiss without sending; a dead gateway disables the input entirely
 * (the reducer refuses the send AND the input paints the reconnect hint).
 *
 * The window itself has no gateway connection. Its view of backend truth — is
 * the gateway up, which recent sessions exist — is pushed in by the primary
 * renderer through main (`onState`), and its text goes back the same road to
 * the primary renderer's normal prompt-submit path.
 */
export function QuickEntryApp() {
  return (
    <I18nProvider configClient={null} initialLocale={getRuntimeI18nLocale()}>
      <QuickComposer />
    </I18nProvider>
  )
}

function deliveryMessage(result: QuickEntrySubmitResult, copy: Translations['settings']['quickEntry']) {
  if (result.code === 'window-expired') {
    return copy.captureExpired
  }
  if (result.code === 'file-missing') {
    return copy.fileMissing.replace('{files}', (result.missing ?? []).join(', '))
  }
  if (result.code === 'file-expired') {
    return copy.fileExpired
  }
  if (result.code === 'submit-identity-mismatch') {
    return copy.wrongChat
  }
  return isQuickEntryUnconfirmed(result) ? copy.unconfirmed : copy.sendFailed
}

function QuickComposer() {
  const inputRef = useRef<HTMLInputElement>(null)
  const submitIdRef = useRef(0)
  const [picking, setPicking] = useState(false)
  const [fileError, setFileError] = useState<null | string>(null)
  const { setLocale, t } = useI18n()
  const copy = t.settings.quickEntry
  const copyRef = useRef(copy)
  copyRef.current = copy

  // The reducer returns { send, state }; this wrapper performs the side effect
  // (hand the payload to the shell, ask to hide) and stores the next state, so
  // the decision stays pure and testable while the effects stay in one place.
  // React may replay reducers in StrictMode. Run IPC once per event instead.
  const [state, setState] = useState(initialQuickComposerState)
  const stateRef = useRef<QuickComposerState>(initialQuickComposerState)
  const dispatch = useCallback((event: QuickComposerEvent) => {
    const current = stateRef.current
    const { send, state: next } = quickComposerReducer(current, event)
    stateRef.current = next
    setState(next)
    const api = window.hermesDesktop?.quickEntry

    if (send) {
      const submitId = submitIdRef.current
      void api
        ?.submit(send)
        .catch(() => ({ ok: false, code: 'delivery-unknown' }))
        .then(result => {
          dispatch(quickEntryResultEvent({ ...result, message: deliveryMessage(result, copyRef.current) }, submitId))

          if (!result.ok) {
            requestAnimationFrame(() => inputRef.current?.focus())
          }
        })
    } else if (!next.visible && current.visible && event.type !== 'blur') {
      api?.dismiss()
    }
  }, [])

  // A capture that leaves the surface unsent is dropped in main too. One that
  // was sent was already spent there, so releasing it is a no-op.
  const windowId = state.window?.id

  useEffect(() => {
    if (!windowId) {
      return
    }

    return () => void window.hermesDesktop?.quickEntry?.releaseWindow(windowId)
  }, [windowId])

  useEffect(() => {
    if (!state.visible) {
      setPicking(false)
    }
  }, [state.visible])

  // A drop only stages the file's local path in main: nothing is uploaded
  // until Enter, and the chip can be removed or the window dismissed first.
  const stageFiles = useCallback(async (files: File[]) => {
    const api = window.hermesDesktop

    for (const file of files) {
      const filePath = api?.getPathForFile?.(file) ?? ''
      const staged = filePath ? await api?.quickEntry?.stageFile?.(filePath).catch(() => null) : null

      if (staged) {
        dispatch({ file: staged, type: 'file' })
      } else {
        setFileError(copyRef.current.fileUnavailable.replace('{file}', file.name || '?'))
      }
    }
    requestAnimationFrame(() => inputRef.current?.focus())
  }, [dispatch])

  const removeFile = useCallback(
    (id: string) => {
      dispatch({ id, type: 'file-remove' })
      void window.hermesDesktop?.quickEntry?.releaseFile?.(id)
    },
    [dispatch]
  )

  useEffect(() => {
    if (!state.visible || state.files.length) {
      setFileError(null)
    }
  }, [state.visible, state.files.length])

  // Re-summoned by the chord: the shell reuses the window, so reset the draft
  // and take the keyboard back for a fresh capture. Also adopt gateway-state
  // pushes (connection + recent sessions) relayed from the primary renderer.
  useEffect(() => {
    const api = window.hermesDesktop?.quickEntry

    const blur = () => {
      setPicking(false)
      dispatch({ type: 'blur' })
    }
    window.addEventListener('blur', blur)
    const offShown = api?.onShown(() => {
      setPicking(false)
      dispatch({ type: 'shown' })
      requestAnimationFrame(() => inputRef.current?.focus())
    })

    const offState = api?.onState(payload => {
      if (payload?.locale) {
        void setLocale(normalizeLocale(payload.locale))
      }
      dispatch({
        connected: payload?.connected === true,
        sessions: Array.isArray(payload?.sessions) ? payload.sessions : [],
        type: 'state'
      })
    })

    const offLateResult = api?.onLateResult(payload => {
      dispatch({
        correlationId: payload.correlationId,
        uncertain: isQuickEntryUnconfirmed(payload.result),
        message: deliveryMessage(payload.result, copyRef.current),
        ok: payload?.result?.ok === true,
        type: 'late-result'
      })
    })

    inputRef.current?.focus()

    return () => {
      window.removeEventListener('blur', blur)
      offShown?.()
      offState?.()
      offLateResult?.()
    }
  }, [dispatch, setLocale])

  return (
    <div
      data-slot="quick-entry-drop"
      onDragOver={event => {
        // Without this the window navigates to a dropped file.
        event.preventDefault()
      }}
      onDrop={event => {
        event.preventDefault()

        if (state.connected && !state.submitting && state.unknownSubmitId === null) {
          void stageFiles(Array.from(event.dataTransfer.files))
        }
      }}
      onKeyDownCapture={event => {
        // Holding Enter can outlive a list refresh or move focus from a pick to the draft.
        // Intercept it before input handlers and the browser's native button activation.
        if (event.repeat && isSubmitEnter(event)) {
          event.preventDefault()
          event.stopPropagation()
        }
      }}
      style={{
        alignItems: 'center',
        background: 'transparent',
        display: 'flex',
        height: '100vh',
        justifyContent: 'center',
        padding: 12,
        width: '100vw'
      }}
    >
      <div
        style={{
          background: 'var(--ui-bg-elevated, var(--background))',
          border: '1px solid var(--ui-stroke-secondary, rgba(127,127,127,0.35))',
          borderRadius: 12,
          // Shadow budget is capped by the 12px transparent padding around the
          // card: extent (offset + blur) beyond 12px gets clipped by the fixed
          // 640x168 window bounds, slicing the gradient into a hard edge.
          // 2 + 8 = 10px stays inside the padding and fades out cleanly.
          boxShadow: '0 2px 8px rgba(0,0,0,0.22)',
          display: 'flex',
          flexDirection: 'column',
          gap: 8,
          padding: '10px 14px',
          width: '100%'
        }}
      >
        {picking ? (
          <QuickEntryWindowPicker
            onCancel={() => {
              setPicking(false)
              requestAnimationFrame(() => inputRef.current?.focus())
            }}
            onPicked={attachment => {
              dispatch({ type: 'window', window: attachment })
              setPicking(false)
              requestAnimationFrame(() => inputRef.current?.focus())
            }}
          />
        ) : null}
        <div style={{ alignItems: 'center', display: picking ? 'none' : 'flex', gap: 10 }}>
          <span
            aria-hidden
            style={{
              color: 'var(--muted-foreground, #8a8a8a)',
              flexShrink: 0,
              fontSize: 15,
              lineHeight: 1,
              userSelect: 'none'
            }}
          >
            ›
          </span>
          <input
            aria-label={copy.enabledTitle}
            autoCapitalize="off"
            autoComplete="off"
            autoCorrect="off"
            disabled={!state.connected}
            onChange={event => dispatch({ draft: event.target.value, type: 'edit' })}
            onKeyDown={event => {
              if (isSubmitEnter(event) && !event.shiftKey) {
                event.preventDefault()
                dispatch({ submitId: ++submitIdRef.current, type: 'submit' })
              } else if (event.key === 'Escape' && !isImeComposing(event)) {
                event.preventDefault()
                dispatch({ type: 'dismiss' })
              }
            }}
            placeholder={state.connected ? copy.ask : copy.disconnected}
            readOnly={state.submitting || state.unknownSubmitId !== null}
            ref={inputRef}
            spellCheck={false}
            style={{
              background: 'transparent',
              border: 'none',
              color: 'var(--foreground, #eee)',
              flex: 1,
              fontFamily: 'inherit',
              fontSize: 15,
              minWidth: 0,
              opacity: state.connected ? 1 : 0.55
            }}
            value={state.draft}
          />
        </div>
        <div style={{ alignItems: 'center', display: picking ? 'none' : 'flex', gap: 8 }}>
          <label
            htmlFor="quick-entry-target"
            style={{
              color: 'var(--muted-foreground, #8a8a8a)',
              flexShrink: 0,
              fontSize: 11,
              userSelect: 'none'
            }}
          >
            {copy.sendTo}
          </label>
          <select
            aria-label={copy.targetSession}
            disabled={
              !state.connected ||
              state.window !== null ||
              state.files.length > 0 ||
              state.submitting ||
              state.unknownSubmitId !== null
            }
            id="quick-entry-target"
            onChange={event => dispatch({ target: event.target.value, type: 'target' })}
            onKeyDown={event => {
              if (event.key === 'Escape' && !isImeComposing(event)) {
                event.preventDefault()
                dispatch({ type: 'dismiss' })
              }
            }}
            style={{
              background: 'transparent',
              border: '1px solid var(--ui-stroke-secondary, rgba(127,127,127,0.35))',
              borderRadius: 6,
              color: 'var(--foreground, #eee)',
              fontSize: 11,
              maxWidth: 320,
              padding: '2px 6px'
            }}
            value={state.target}
          >
            <option style={QUICK_TARGET_OPTION_STYLE} value={QUICK_TARGET_CURRENT}>
              {copy.currentChat}
            </option>
            <option style={QUICK_TARGET_OPTION_STYLE} value={QUICK_TARGET_NEW}>
              {copy.newSession}
            </option>
            {!quickTargetAvailable(state.target, state.sessions) && (
              <option disabled style={QUICK_TARGET_OPTION_STYLE} value={state.target}>
                {state.target}
              </option>
            )}
            {state.sessions.map(session => (
              <option key={session.id} style={QUICK_TARGET_OPTION_STYLE} value={session.id}>
                {session.title}
              </option>
            ))}
          </select>
          <span style={{ flex: 1 }} />
          {state.files.map(file => (
            <span
              data-slot="quick-entry-file"
              key={file.id}
              style={{ alignItems: 'center', display: 'flex', gap: 4, maxWidth: 180, minWidth: 0 }}
            >
              <span
                style={{
                  color: 'var(--foreground, #eee)',
                  fontSize: 11,
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap'
                }}
              >
                {file.label}
              </span>
              <button
                aria-label={copy.fileRemove.replace('{file}', file.label)}
                disabled={state.submitting || state.unknownSubmitId !== null}
                onClick={() => removeFile(file.id)}
                style={QUICK_ENTRY_SMALL_BUTTON_STYLE}
                type="button"
              >
                ×
              </button>
            </span>
          ))}
          {state.window ? (
            <span
              data-slot="quick-entry-window"
              style={{ alignItems: 'center', display: 'flex', gap: 6, maxWidth: 300, minWidth: 0 }}
            >
              <img
                alt=""
                src={state.window.preview}
                style={{
                  border: '1px solid var(--ui-stroke-secondary, rgba(127,127,127,0.35))',
                  borderRadius: 4,
                  height: 24
                }}
              />
              <span
                style={{
                  color: 'var(--foreground, #eee)',
                  fontSize: 11,
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap'
                }}
              >
                {state.window.label}
              </span>
              <button
                aria-label={copy.windowRemove}
                onClick={() => dispatch({ type: 'window', window: null })}
                style={QUICK_ENTRY_SMALL_BUTTON_STYLE}
                type="button"
              >
                ×
              </button>
            </span>
          ) : window.hermesDesktop?.quickEntry?.listWindows ? (
            <button
              disabled={!state.connected || state.submitting || state.unknownSubmitId !== null}
              onClick={() => setPicking(true)}
              style={QUICK_ENTRY_SMALL_BUTTON_STYLE}
              type="button"
            >
              {copy.attachWindow}
            </button>
          ) : null}
        </div>
        {fileError && !state.error ? (
          <div role="alert" style={{ color: 'var(--destructive, #ef4444)', fontSize: 11 }}>
            {fileError}
          </div>
        ) : null}
        {state.error ? (
          <div role="alert" style={{ color: 'var(--destructive, #ef4444)', fontSize: 11 }}>
            {state.error}
            {state.windowSpent && state.unknownSubmitId === null ? (
              <div data-slot="quick-entry-window-spent">{copy.windowReattach}</div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  )
}
