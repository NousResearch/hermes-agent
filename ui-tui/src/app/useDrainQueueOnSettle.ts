import { useEffect } from 'react'

import type { QueueItem } from '../hooks/useQueue.js'

import type { ComposerActions, ComposerRefs, UiState } from './interfaces.js'
import { patchUiState } from './uiStore.js'

/**
 * Drain one queued message whenever the session settles (busy → false): agent turn ends, interrupt,
 * shell.exec finishes, error recovered, or the session first comes up with pre-queued messages.
 * Without this, shell.exec and error paths never emit message.complete, so anything enqueued while
 * `!sleep` / a failed turn was running would stay stuck forever.
 */
export function useDrainQueueOnSettle(
  ui: Pick<UiState, 'busy' | 'gatewayConnected' | 'sid'>,
  composerActions: ComposerActions,
  composerRefs: ComposerRefs,
  sendQueued: (item: QueueItem) => void
): void {
  useEffect(() => {
    if (
      !ui.sid ||
      ui.gatewayConnected === false ||
      ui.busy ||
      composerRefs.queueEditRef.current !== null ||
      composerRefs.queueRef.current.length === 0
    ) {
      return
    }

    const next = composerActions.dequeue()

    if (next) {
      patchUiState({ busy: true, status: 'running…' })
      sendQueued(next)
    }
  }, [ui.sid, ui.busy, ui.gatewayConnected, composerActions, composerRefs, sendQueued])
}
