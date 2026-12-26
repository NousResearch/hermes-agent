import { stopVoicePlayback } from '@/lib/voice-playback'
import { $voicePlayback } from '@/store/voice-playback'
import { $bargeInEnabled } from '@/store/voice-prefs'

/** Cut TTS when haltRun fires during speech or an active run, if barge-in is armed. */
export function haltPlaybackForBargeIn(busy: boolean): boolean {
  if (!$bargeInEnabled.get()) {
    return false
  }

  if ($voicePlayback.get().status !== 'speaking' && !busy) {
    return false
  }

  stopVoicePlayback()

  return true
}
