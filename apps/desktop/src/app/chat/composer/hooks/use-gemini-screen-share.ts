import { useStore } from '@nanostores/react'
import { useCallback, useEffect } from 'react'

import { useI18n } from '@/i18n'
import { $geminiScreenSharing, startGeminiScreenShare, stopGeminiScreenShare } from '@/lib/gemini-screen-share'
import { notifyError } from '@/store/notifications'

import type { GeminiScreenShareControls } from '../portal/types'

/** Feature-detect capture: Electron and secure web tabs, never a user-agent string. */
export function canShareScreen(): boolean {
  if (typeof navigator === 'undefined' || typeof navigator.mediaDevices?.getDisplayMedia !== 'function') {
    return false
  }

  return typeof window === 'undefined' || window.isSecureContext !== false
}

/** A dismissed or blocked picker is not an error worth a toast; other failures are. */
function pickerDismissed(error: unknown): boolean {
  const name = (error as { name?: unknown } | null)?.name

  return name === 'AbortError' || name === 'NotAllowedError'
}

function stopCapture(): void {
  // Also cancels a picker still open (sharing is not true until a stream is chosen).
  stopGeminiScreenShare()
}

interface GeminiScreenShareState {
  /** Durable chat key: another chat must never inherit this screen capture. */
  contextKey?: null | string
  /** True only while a connected Gemini Live call can receive screen frames. */
  enabled: boolean
  /** A hidden or kept-alive composer must release the capture. */
  visible?: boolean
}

export function useGeminiScreenShare({
  contextKey,
  enabled,
  visible = true
}: GeminiScreenShareState): GeminiScreenShareControls {
  const sharing = useStore($geminiScreenSharing)
  const { t } = useI18n()
  const available = canShareScreen()

  useEffect(() => {
    if (!enabled || !visible) {
      stopCapture()
    }
  }, [enabled, t, visible])

  // Cleanup on chat switch and unmount: a capture never outlives the composer that started it.
  useEffect(() => () => stopCapture(), [contextKey])

  const onStart = useCallback(() => {
    if (!enabled || !visible || !canShareScreen()) {
      return
    }

    let pending: Promise<void>

    try {
      // Directly in the click handler: the display picker needs transient user activation.
      pending = startGeminiScreenShare()
    } catch (error) {
      if (!pickerDismissed(error)) {
        notifyError(error, t.composer.screenShareFailed)
      }

      return
    }

    void pending.catch(error => {
      if (!pickerDismissed(error)) {
        notifyError(error, t.composer.screenShareFailed)
      }
    })
  }, [enabled, t, visible])

  const onStop = useCallback(() => {
    stopGeminiScreenShare()
  }, [])

  return { active: enabled && visible && sharing, available, onStart, onStop }
}
