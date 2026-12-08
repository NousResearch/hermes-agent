import { type ClipboardEvent, type DragEvent, useEffect, useReducer, useRef } from 'react'

import { FileImage, FileText, FolderOpen, X } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import {
  initialQuickComposerState,
  QUICK_TARGET_CURRENT,
  QUICK_TARGET_NEW,
  type QuickComposerEvent,
  quickComposerReducer,
  type QuickComposerState,
  quickEntryResultEvent
} from '@/store/quick-entry'

import { collectQuickEntryAttachments, transferHasFiles } from './quick-entry-attachments'

// Native select popups do not reliably inherit the closed control's colors.
// Paint both sides of the contrast pair on every option so Chromium cannot
// combine a dark-theme foreground with an OS-provided light popup surface.
const QUICK_TARGET_OPTION_STYLE = {
  backgroundColor: 'var(--ui-bg-elevated, var(--background))',
  color: 'var(--ui-text-primary, var(--foreground))'
}

const ATTACHMENT_ICONS = { file: FileText, folder: FolderOpen, image: FileImage } as const

/**
 * The Quick Entry composer — the whole renderer surface of the global-hotkey
 * mini window. Deliberately one input plus a session-target picker, and the
 * files pasted or dropped onto it: this is a capture surface, not a second chat.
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
  const inputRef = useRef<HTMLInputElement>(null)
  const submitIdRef = useRef(0)

  // The reducer returns { send, state }; this wrapper performs the side effect
  // (hand the payload to the shell, ask to hide) and stores the next state, so
  // the decision stays pure and testable while the effects stay in one place.
  const [state, dispatch] = useReducer((current: QuickComposerState, event: QuickComposerEvent) => {
    const { send, state: next } = quickComposerReducer(current, event)
    const api = window.hermesDesktop?.quickEntry

    if (send) {
      const submitId = submitIdRef.current
      void api?.submit(send).then(result => {
        dispatch(quickEntryResultEvent(result, submitId))

        if (!result.ok) {
          requestAnimationFrame(() => inputRef.current?.focus())
        }
      })
    } else if (!next.visible && current.visible) {
      api?.dismiss()
    }

    return next
  }, initialQuickComposerState)

  // Re-summoned by the chord: the shell reuses the window, so reset the draft
  // and take the keyboard back for a fresh capture. Also adopt gateway-state
  // pushes (connection + recent sessions) relayed from the primary renderer.
  useEffect(() => {
    const api = window.hermesDesktop?.quickEntry

    const offShown = api?.onShown(() => {
      dispatch({ type: 'shown' })
      requestAnimationFrame(() => inputRef.current?.focus())
    })

    const offState = api?.onState(payload => {
      dispatch({
        connected: payload?.connected === true,
        sessions: Array.isArray(payload?.sessions) ? payload.sessions : [],
        type: 'state'
      })
    })

    const offLateResult = api?.onLateResult(payload => {
      dispatch({
        message: payload?.result?.message ?? 'Hermes could not deliver the prompt.',
        ok: payload?.result?.ok === true,
        type: 'late-result'
      })
    })

    inputRef.current?.focus()

    return () => {
      offShown?.()
      offState?.()
      offLateResult?.()
    }
  }, [])

  // Files and images ride the prompt as local paths (see quick-entry-attachments).
  const attachFrom = (transfer: DataTransfer) => {
    void collectQuickEntryAttachments(transfer, window.hermesDesktop).then(({ attachments, rejected }) => {
      if (attachments.length > 0 || rejected.length > 0) {
        dispatch({ attachments, rejected, type: 'attach' })
      }

      requestAnimationFrame(() => inputRef.current?.focus())
    })
  }

  const handlePaste = (event: ClipboardEvent<HTMLInputElement>) => {
    // Text pastes stay native. A Finder copy also carries the file NAME as
    // text, so a paste that holds files attaches them instead of typing that.
    if (!transferHasFiles(event.clipboardData)) {
      return
    }

    event.preventDefault()
    attachFrom(event.clipboardData)
  }

  // Every drop is handled here: an unhandled file drop would navigate the
  // window to the file.
  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.dataTransfer.dropEffect = state.connected && transferHasFiles(event.dataTransfer) ? 'copy' : 'none'
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()

    if (state.connected && transferHasFiles(event.dataTransfer)) {
      attachFrom(event.dataTransfer)
    }
  }

  return (
    <div
      onDragOver={handleDragOver}
      onDrop={handleDrop}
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
        <div style={{ alignItems: 'center', display: 'flex', gap: 10 }}>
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
            aria-label="Quick Entry"
            autoCapitalize="off"
            autoComplete="off"
            autoCorrect="off"
            disabled={!state.connected}
            onBlur={event => {
              // Moving focus to the target picker is not leaving the window.
              if (!event.relatedTarget) {
                dispatch({ type: 'blur' })
              }
            }}
            onChange={event => dispatch({ draft: event.target.value, type: 'edit' })}
            onKeyDown={event => {
              if (isSubmitEnter(event) && !event.shiftKey) {
                event.preventDefault()
                dispatch({ submitId: ++submitIdRef.current, type: 'submit' })
              } else if (event.key === 'Escape') {
                event.preventDefault()
                dispatch({ type: 'dismiss' })
              }
            }}
            onPaste={handlePaste}
            placeholder={
              state.connected
                ? state.attachments.length > 0
                  ? 'Add a message, or press Enter to send'
                  : 'Ask Hermes… (paste or drop files to attach)'
                : 'Not connected — open Hermes to reconnect'
            }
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
        <div style={{ alignItems: 'center', display: 'flex', gap: 8 }}>
          <label
            htmlFor="quick-entry-target"
            style={{
              color: 'var(--muted-foreground, #8a8a8a)',
              flexShrink: 0,
              fontSize: 11,
              userSelect: 'none'
            }}
          >
            Send to
          </label>
          <select
            aria-label="Target session"
            disabled={!state.connected}
            id="quick-entry-target"
            onChange={event => dispatch({ target: event.target.value, type: 'target' })}
            onKeyDown={event => {
              if (event.key === 'Escape') {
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
              Current chat
            </option>
            <option style={QUICK_TARGET_OPTION_STYLE} value={QUICK_TARGET_NEW}>
              New session
            </option>
            {state.sessions.map(session => (
              <option key={session.id} style={QUICK_TARGET_OPTION_STYLE} value={session.id}>
                {session.title}
              </option>
            ))}
          </select>
          {state.attachments.length > 0 ? (
            <ul
              aria-label="Attachments"
              style={{
                display: 'flex',
                flex: 1,
                gap: 4,
                listStyle: 'none',
                margin: 0,
                minWidth: 0,
                overflowX: 'auto',
                padding: 0
              }}
            >
              {state.attachments.map(attachment => {
                const Icon = ATTACHMENT_ICONS[attachment.kind]

                return (
                  <li
                    key={attachment.path}
                    style={{
                      alignItems: 'center',
                      border: '1px solid var(--ui-stroke-secondary, rgba(127,127,127,0.35))',
                      borderRadius: 6,
                      color: 'var(--foreground, #eee)',
                      display: 'flex',
                      flexShrink: 0,
                      fontSize: 11,
                      gap: 4,
                      padding: '1px 2px 1px 6px'
                    }}
                    title={attachment.path}
                  >
                    <Icon aria-hidden size={12} />
                    <span style={{ maxWidth: 140, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {attachment.label}
                    </span>
                    <button
                      aria-label={`Remove ${attachment.label}`}
                      disabled={state.submitting}
                      onClick={() => {
                        dispatch({ path: attachment.path, type: 'detach' })
                        requestAnimationFrame(() => inputRef.current?.focus())
                      }}
                      style={{
                        alignItems: 'center',
                        background: 'transparent',
                        border: 'none',
                        color: 'var(--muted-foreground, #8a8a8a)',
                        cursor: 'pointer',
                        display: 'flex',
                        padding: 1
                      }}
                      type="button"
                    >
                      <X aria-hidden size={11} />
                    </button>
                  </li>
                )
              })}
            </ul>
          ) : null}
        </div>
        {state.error ? (
          <div role="alert" style={{ color: 'var(--destructive, #ef4444)', fontSize: 11 }}>
            {state.error}
          </div>
        ) : null}
      </div>
    </div>
  )
}
