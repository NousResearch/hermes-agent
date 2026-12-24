import { useStore } from '@nanostores/react'
import { type MutableRefObject, useEffect, useRef } from 'react'

import { $remoteLaunchActive, $remoteLaunchPicture } from '@/store/remote-launch'
import {
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  setFreshDraftReady,
  setMessages,
  setSelectedStoredSessionId
} from '@/store/session'
import { markSelectionRestore } from '@/store/session-states'
import { loadTranscriptTail } from '@/store/transcript-tail-cache'
import { launchesOnThisMachine } from '@/store/windows'

import { transcriptRestScope } from './use-session-actions/provisional-transcript'
import { rememberedOwnerForResume } from './use-session-actions/remembered-owner'
import { ambientResumeConnectionId } from './use-session-actions/resume-owner'

/** Its saved messages, read under the owner the resume will ask. An unknown owner shows none. */
function savedMessages(storedSessionId: string) {
  if ($remoteLaunchActive.get()) {
    const pic = $remoteLaunchPicture.get()
    return pic && pic.lastSessionId === storedSessionId ? pic.lastMessages : []
  }

  const owner = rememberedOwnerForResume(storedSessionId)
  const row = ownerLookupSessionRows().find(session => sessionMatchesStoredId(session, storedSessionId))
  const scope = owner || row?.profile ? transcriptRestScope(owner, row, ambientResumeConnectionId()) : undefined

  return (scope && loadTranscriptTail(storedSessionId, scope)) || []
}

/** Puts a chat on screen from the copy saved when it was last open. */
function showSavedCopy(storedSessionId: string): void {
  setFreshDraftReady(false)
  setSelectedStoredSessionId(storedSessionId)
  setMessages(savedMessages(storedSessionId))
}

/** The chat a launch reopens, before the first render: the tabs stay as the last launch left them. */
export function showReopenedChat(storedSessionId: string): void {
  markSelectionRestore()
  showSavedCopy(storedSessionId)
}

/**
 * While this machine's gateway is still starting, the routed chat shows its saved copy. Display only:
 * the first connection takes the copy back, in the commit that resumes the chat, so the resume runs
 * as for any chat opened from nothing.
 */
export function useSavedChatPreview(
  gatewayState: string,
  routedSessionId: null | string,
  selectedStoredSessionIdRef: MutableRefObject<null | string>
): void {
  const remoteLaunchActive = useStore($remoteLaunchActive)
  const connectedRef = useRef(false)
  // What `showReopenedChat` put on screen, if anything.
  const shownRef = useRef(selectedStoredSessionIdRef.current)

  // Runs before use-route-resume's own effect, which resumes the routed chat on the first connection.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot lifecycle latches, not atom mirrors
  useEffect(() => {
    connectedRef.current ||= gatewayState === 'open'
    const show = connectedRef.current || (!launchesOnThisMachine() && !remoteLaunchActive) ? null : routedSessionId

    if (show === shownRef.current) {
      return
    }

    if (shownRef.current && shownRef.current === selectedStoredSessionIdRef.current) {
      if (connectedRef.current) {
        // Handing the chat over is not the user moving to it either.
        markSelectionRestore()
      }

      setSelectedStoredSessionId(null)
      selectedStoredSessionIdRef.current = null
      setMessages([])
    }

    shownRef.current = show

    if (show) {
      showSavedCopy(show)
      selectedStoredSessionIdRef.current = show
    }
  }, [gatewayState, remoteLaunchActive, routedSessionId, selectedStoredSessionIdRef])
}
