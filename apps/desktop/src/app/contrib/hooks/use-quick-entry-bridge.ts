import { useEffect, useRef } from 'react'

import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { useI18n } from '@/i18n'
import { attachmentId } from '@/lib/chat-runtime'
import { type ComposerAttachment, createComposerAttachmentOccurrenceId } from '@/store/composer'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { chatAgentOwner } from '@/store/focused-agent'
import { $activeGatewayProfile, $newChatConnectionId, $newChatProfile, $newChatRoute } from '@/store/profile'
import {
  initQuickEntryBridge,
  QUICK_TARGET_CURRENT,
  QUICK_TARGET_NEW,
  type QuickEntryRecipient,
  type QuickEntrySessionOption,
  type QuickEntrySubmitResult,
  type QuickEntryWindowImage,
  sameQuickEntryRecipient,
  setQuickEntrySubmitHandler
} from '@/store/quick-entry'
import {
  $activeSessionId,
  $connection,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionOwnerHintsVersion,
  $sessions
} from '@/store/session'
import { sessionTileDelegate } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'

interface QuickEntryBridgeParams {
  submitText: (
    text: string,
    options?: {
      attachments?: ComposerAttachment[]
      onDeliveryUnknown?: () => void
      onAccepted?: (identity: QuickEntryAcceptedIdentity) => void
    }
  ) => Promise<boolean> | boolean
  submitTextToNewSession: (text: string, owner?: string) => Promise<{ runtimeSessionId: string; sessionId: string }>
}

/** Exact session identity that accepted a prompt (runtime + durable stored id). */
interface QuickEntryAcceptedIdentity {
  runtimeSessionId: string
  storedSessionId: null | string
}

// The picker is a capture aid, not a session browser — a handful of recent
// rows is the whole point.
const QUICK_ENTRY_SESSION_OPTIONS = 5

/**
 * `submitText` resolves false when a pre-submit guard declines the prompt
 * without throwing (for example, while the target is busy). That is a failed
 * delivery, not an acknowledgement of success.
 */
export function quickEntrySubmitAck(
  submitted: boolean,
  identity?: null | QuickEntryAcceptedIdentity
): QuickEntrySubmitResult {
  if (!submitted) {
    return {
      code: 'submit-rejected',
      message: 'The prompt was not accepted.',
      ok: false,
      retryable: true
    }
  }

  // An accepted prompt names the session that accepted it. A submit that
  // resolved true without an identity callback (slash commands, which never
  // reach prompt.submit) still acknowledges, but claims no backend session.
  return identity
    ? { ok: true, runtimeSessionId: identity.runtimeSessionId, sessionId: identity.storedSessionId }
    : { ok: true }
}

/** The reviewed window capture as an explicit image attachment of this one
 *  send, never added to (or swept up with) the main composer's own chips. */
export function quickEntryWindowAttachment(image: QuickEntryWindowImage): ComposerAttachment {
  return {
    detail: image.path,
    id: attachmentId('image', image.path),
    kind: 'image',
    label: 'window.png',
    occurrenceId: createComposerAttachmentOccurrenceId(),
    path: image.path
  }
}

/** A file staged in Quick Entry, sent with this one prompt the same way a
 *  file picked in the main composer is: as an explicit attachment. */
export function quickEntryFileAttachment(file: QuickEntryWindowImage): ComposerAttachment {
  return {
    detail: file.path,
    id: attachmentId('file', file.path),
    kind: 'file',
    label: file.label,
    occurrenceId: createComposerAttachmentOccurrenceId(),
    path: file.path,
    refText: `@file:${formatRefValue(file.path)}`
  }
}

/** The chat in front of this window right now, and the agent and machine its
 *  Send goes to: the same owner lookup Send uses (`chatAgentOwner`), which for
 *  a fresh draft is `resolveNewChatOwnerRoute`. Null when that owner is
 *  unknown or ambiguous, so nothing can be pinned to a guess. Staged Quick
 *  Entry files are pinned to this at drop and re-checked at send. */
export function quickEntryCurrentRecipient(): null | QuickEntryRecipient {
  const stored = $selectedStoredSessionId.get()
  const chat = stored ?? $activeSessionId.get() ?? null
  const owner = chatAgentOwner(stored)

  if (!owner) {
    return null
  }

  const machine = owner.connectionId || 'local'
  const session = chat ? $sessions.get().find(row => row.id === chat) : undefined
  const machineLabel = $connectionsRegistry.get()?.connections.find(row => row.id === machine)?.label
  const title = session?.title?.trim() || session?.preview?.trim()

  return {
    agent: owner.profile,
    chat,
    machine,
    ...(machineLabel ? { machineLabel } : {}),
    ...(title ? { title } : {})
  }
}

function sessionOptions(): QuickEntrySessionOption[] {
  return $sessions
    .get()
    .filter(session => !session.archived)
    .slice(0, QUICK_ENTRY_SESSION_OPTIONS)
    .map(session => ({
      id: session.id,
      title: session.title?.trim() || session.preview?.trim() || session.id
    }))
}

/**
 * Wires the global-hotkey Quick Entry window back into the app, both ways:
 *
 * - **Inbound:** text captured there is routed by target and submitted through
 *   THIS window's normal prompt machinery — current chat rides `submitText`, a
 *   picked stored session rides the session-tile delegate (resume + submit,
 *   background, without touching the primary view — the same path tiled
 *   sessions use), and "new session" is a fresh draft + submit, exactly what
 *   clicking New Chat and typing does. One submit pipeline, no bespoke RPC.
 * - **Outbound:** gateway connection state + the recent-session list are pushed
 *   to the quick window (via main, which caches the latest push), so its input
 *   disables with a reconnect hint whenever the backend is unreachable.
 *
 * Handlers register ONCE through refs tracking the latest callbacks —
 * re-registering on identity churn leaves a nulled-handler window that can drop
 * a submit (the same bug shape use-pet-bridge guards). Primary window only: a
 * secondary session window must not also claim the global capture channel, or
 * one keystroke would send N prompts.
 */
export function useQuickEntryBridge({ submitText, submitTextToNewSession }: QuickEntryBridgeParams): void {
  const { locale } = useI18n()
  const submitTextRef = useRef(submitText)
  submitTextRef.current = submitText
  const submitNewRef = useRef(submitTextToNewSession)
  submitNewRef.current = submitTextToNewSession

  useEffect(() => {
    if (isAuxiliaryWindow()) {
      return
    }

    setQuickEntrySubmitHandler(async ({ correlationId, files, image, recipient, target, text }) => {
      let acknowledged = false

      const ack = (result: QuickEntrySubmitResult) => {
        if (acknowledged) {
          return
        }

        acknowledged = true
        window.hermesDesktop?.quickEntry?.ackSubmit(correlationId, result)
      }

      if (target === QUICK_TARGET_NEW) {
        // Create and submit as one route-neutral operation so drift cannot
        // orphan the new session (#85590).
        try {
          const created = await submitNewRef.current(text, correlationId)
          ack({ ok: true, runtimeSessionId: created.runtimeSessionId, sessionId: created.sessionId })
        } catch (error) {
          ack({
            code: 'submit-failed',
            message: error instanceof Error ? error.message : String(error),
            ok: false,
            retryable: true
          })
        }

        return
      }

      if (target !== QUICK_TARGET_CURRENT) {
        // A picked stored session: resume + submit in the background through
        // the session-tile delegate so the primary view stays where it is.
        const delegate = sessionTileDelegate()

        if (delegate) {
          let promptDispatched = false

          try {
            const runtimeId = await delegate.resumeTile(target)
            promptDispatched = true
            const accepted = await delegate.submitToSession(runtimeId, text)

            if (accepted.storedSessionId !== target) {
              // The backend accepted the prompt, but the accepted runtime is not
              // bound to the requested stored session (or the binding is
              // unprovable). Never report success for a session this request
              // did not prove it used.
              ack({
                code: 'submit-identity-mismatch',
                message: 'The prompt was accepted by a different session than the one requested.',
                ok: false,
                retryable: false
              })

              return
            }

            ack({ ok: true, runtimeSessionId: accepted.runtimeSessionId, sessionId: accepted.storedSessionId })
          } catch (error) {
            if (promptDispatched) {
              ack({
                code: 'submit-failed',
                message: 'The selected session prompt was dispatched, but backend acceptance is unknown.',
                ok: false,
                retryable: false
              })

              return
            }

            ack({
              code: 'submit-failed',
              message: error instanceof Error ? error.message : String(error),
              ok: false,
              retryable: true
            })
          }

          return
        }

        ack({
          code: 'submit-unavailable',
          message: 'The selected session submit path is unavailable.',
          ok: false,
          retryable: true
        })

        return
      }

      // Files were shown going to one chat. If another chat, machine or agent
      // is in front now (or that chat is gone), nothing is sent and the quick
      // window keeps the draft and chips.
      const targetChanged: QuickEntrySubmitResult = {
        code: 'target-changed',
        message: 'The chat in front changed since the files were attached.',
        ok: false,
        retryable: true
      }

      if (files?.length && !sameQuickEntryRecipient(recipient, quickEntryCurrentRecipient())) {
        ack(targetChanged)

        return
      }

      let acceptedIdentity: null | QuickEntryAcceptedIdentity = null
      let uncertain = false
      let retargeted = false
      const unknown: QuickEntrySubmitResult = {
        code: 'delivery-unknown',
        message: 'Delivery unconfirmed. Check the chat before sending again.',
        ok: false,
        retryable: false
      }

      try {
        const submitted = await submitTextRef.current(text, {
          // Omission would inherit the primary composer’s staged files.
          attachments: [
            ...(image ? [quickEntryWindowAttachment(image)] : []),
            ...(files ?? []).map(quickEntryFileAttachment)
          ],
          // The check above reads the selection; Send may still re-home a stale one onto the
          // durable route (after a reconnect). Pin the files to the chat they were shown going to.
          ...(files?.length && {
            pinnedStoredSessionId: $selectedStoredSessionId.get() ?? null,
            onTargetChanged: () => {
              retargeted = true
            }
          }),
          onDeliveryUnknown: () => {
            uncertain = true
          },
          onAccepted: identity => {
            acceptedIdentity = identity
          }
        })

        ack(
          !submitted && retargeted
            ? targetChanged
            : !submitted && uncertain
              ? unknown
              : quickEntrySubmitAck(submitted, acceptedIdentity)
        )
      } catch (error) {
        ack(
          uncertain
            ? unknown
            : {
                code: 'submit-failed',
                message: error instanceof Error ? error.message : String(error),
                ok: false,
                retryable: true
              }
        )
      }
    })

    const dispose = initQuickEntryBridge()

    return () => {
      setQuickEntrySubmitHandler(null)
      dispose()
    }
  }, [])

  // Push gateway truth into the quick window whenever it changes: connection
  // state gates its input; the recent-session list feeds its target picker.
  useEffect(() => {
    if (isAuxiliaryWindow()) {
      return
    }

    const api = window.hermesDesktop?.quickEntry

    if (!api?.pushState) {
      return
    }

    const push = () => {
      api.pushState({
        connected: $gatewayState.get() === 'open',
        current: quickEntryCurrentRecipient(),
        locale,
        sessions: sessionOptions()
      })
    }

    push()

    // Every atom the recipient's owner lookup reads (the chat, its owner hints
    // and rows, and for a draft the new-chat route, pin and source), so the
    // pinned name and the send-time check always see where Send would go.
    const offs = [
      $gatewayState,
      $sessions,
      $activeSessionId,
      $selectedStoredSessionId,
      $sessionOwnerHintsVersion,
      $connection,
      $connectionsRegistry,
      $activeGatewayProfile,
      $newChatRoute,
      $newChatProfile,
      $newChatConnectionId
    ].map(store => (store as { listen: (cb: () => void) => () => void }).listen(push))

    return () => offs.forEach(off => off())
  }, [locale])
}
