import { useEffect, useRef } from 'react'

import { sendPetQuestion } from '@/app/session/hooks/use-prompt-actions/pet-question'
import { $petInfo, setPetActivity } from '@/store/pet'
import { setPetScale } from '@/store/pet-gallery'
import {
  setPetOverlayOpenAppHandler,
  setPetOverlayPetAskHandler,
  setPetOverlayScaleHandler,
  setPetOverlaySubmitHandler
} from '@/store/pet-overlay'
import { sayPetMessage } from '@/store/pet-plugin-messages'
import { currentSessionId } from '@/store/preview-ownership'
import { $sessions } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $attentionSessionIds, $workingSessionIds } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import type { GatewayRequester } from '../types'

/**
 * Mirror "any open session is running the agent" into the pet's `busy` flag.
 *
 * `toolRunning` / `reasoning` are set only inside the per-session message-stream
 * hook (`use-message-stream/gateway-event.ts`), which is mounted for the
 * foreground session alone — so a background session running tools left the pet
 * stuck in `idle` (#84282). `$workingSessionIds` is a store-level computed over
 * every session's authoritative `busy` state (the same cross-session source
 * `$attentionSessionIds` provides for the `waiting` pose), so it stays live
 * regardless of which session is rendered. `derivePetState` maps `busy` to the
 * `run` pose, so any working session — foreground or background — now animates
 * the pet, while the foreground stream's finer `toolRunning` / `reasoning`
 * signals still refine run-vs-review for the visible session.
 */
export function syncPetBusyFromSessions(): void {
  setPetActivity({ busy: $workingSessionIds.get().length > 0 })
}

interface PetBridgeParams {
  openStoredSession: (sessionId: string, session: SessionInfo) => void
  requestGateway: GatewayRequester
  submitText: (text: string) => Promise<unknown> | unknown
}

/**
 * Wires the popped-out pet overlay back into the app: submit a prompt, resize,
 * and open the most-recent thread, plus mirroring "a session is awaiting the
 * user" into the pet's pose. Handlers register ONCE through refs tracking the
 * latest callbacks — re-registering on identity churn leaves a nulled-handler
 * window that can drop a submit. Primary window only.
 */
export function usePetBridge({ openStoredSession, requestGateway, submitText }: PetBridgeParams): void {
  const submitTextRef = useRef(submitText)
  submitTextRef.current = submitText
  const openStoredSessionRef = useRef(openStoredSession)
  openStoredSessionRef.current = openStoredSession
  const requestGatewayRef = useRef(requestGateway)
  requestGatewayRef.current = requestGateway

  useEffect(() => {
    if (isAuxiliaryWindow()) {
      return
    }

    setPetOverlaySubmitHandler(text => void submitTextRef.current(text))
    // Chatbox question (the companion): ask the FOCUSED session's side through
    // sendPetQuestion (persona + registry note + thread row); a failed send
    // surfaces as a transient error bubble — the overlay shows no inline error.
    setPetOverlayPetAskHandler(text => {
      const sessionId = currentSessionId($focusedStoredSessionId.get()) ?? ''

      void sendPetQuestion(requestGatewayRef.current, sessionId, text).then(result => {
        if (!result.ok) {
          sayPetMessage('pet', $petInfo.get().displayName?.trim() || 'Pet', `couldn't ask: ${result.error}`, {
            tone: 'error'
          })
        }
      })
    })
    // Alt+wheel resize from the popped-out pet — persist through this window's
    // gateway (the overlay has none) so it survives restart.
    setPetOverlayScaleHandler(scale => setPetScale(requestGatewayRef.current, scale))
    // Mail icon: $sessions is most-recent-first; the pet is global, so "most
    // recent" is the right target.
    setPetOverlayOpenAppHandler(() => {
      const recent = $sessions.get()[0]

      if (recent?.id) {
        openStoredSessionRef.current(recent.id, recent)
      }
    })

    return () => {
      setPetOverlaySubmitHandler(null)
      setPetOverlayPetAskHandler(null)
      setPetOverlayOpenAppHandler(null)
      setPetOverlayScaleHandler(null)
    }
  }, [])

  // Mirror "a session is blocked on the user" (clarify/approval) into the pet's
  // awaitingInput flag so it shows the `waiting` pose.
  useEffect(() => {
    const sync = () => setPetActivity({ awaitingInput: $attentionSessionIds.get().length > 0 })

    sync()

    return $attentionSessionIds.listen(sync)
  }, [])

  // Mirror "any session is running the agent" into the pet's busy flag so the
  // pet reacts to background sessions too, not just the foreground one (#84282).
  useEffect(() => {
    syncPetBusyFromSessions()

    return $workingSessionIds.listen(syncPetBusyFromSessions)
  }, [])
}
