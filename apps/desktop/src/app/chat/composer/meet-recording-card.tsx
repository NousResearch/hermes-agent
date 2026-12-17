import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import type { MeetCopy } from '@/i18n/types_meet'
import {
  $meetRecording,
  discardMeetRecording,
  type MeetOwner,
  type MeetStopCause,
  pauseMeetRecording,
  resumeMeetRecording,
  sameMeetOwner,
  stopMeetRecording
} from '@/store/meet'

const STOP_CAUSE_KEY: Record<MeetStopCause, keyof MeetCopy['recording']['stopCause']> = {
  user: 'user',
  hidden: 'hidden',
  sleep: 'sleep',
  'owner-changed': 'ownerChanged',
  disconnected: 'disconnected',
  'device-ended': 'deviceEnded',
  limit: 'limit',
  silence: 'silence',
  failed: 'failed'
}

export function formatMeetDuration(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000))
  const minutes = Math.floor(total / 60)
  const seconds = total % 60

  return `${minutes}:${String(seconds).padStart(2, '0')}`
}

export function formatMeetBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`
  }

  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/**
 * Visible card for the in-memory mic recording: where it goes, its state, the
 * user's controls and a factual receipt. Hidden from any other owner.
 */
export function MeetRecordingCard({ m, owner }: { m: MeetCopy; owner: MeetOwner }) {
  const recording = useStore($meetRecording)
  const r = m.recording

  if (!recording) {
    return null
  }

  if (!sameMeetOwner(recording.owner, owner)) {
    return (
      <p className="text-sm" data-meet-recording-owner-locked role="status">
        {r.ownerLocked(recording.owner.profile)}
      </p>
    )
  }

  const { snapshot, stopCause } = recording
  const live = snapshot.state === 'recording' || snapshot.state === 'paused' || snapshot.state === 'starting'

  return (
    <section
      aria-label={r.heading}
      className="flex flex-col gap-2 rounded-md border px-3 py-2 text-sm"
      data-meet-recording={snapshot.state}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-medium">{r.heading}</span>
        <span aria-live="polite" className="text-muted-foreground text-xs" role="status">
          {r.state[snapshot.state]} · {formatMeetDuration(snapshot.elapsedMs)}
        </span>
      </div>
      <span className="text-muted-foreground text-xs" data-meet-recording-destination>
        {r.destination}
      </span>
      <div className="flex flex-wrap gap-2">
        {snapshot.state === 'recording' ? (
          <Button onClick={() => pauseMeetRecording()} size="sm" type="button" variant="outline">
            {r.pause}
          </Button>
        ) : null}
        {snapshot.state === 'paused' ? (
          <Button onClick={() => resumeMeetRecording()} size="sm" type="button" variant="outline">
            {r.resume}
          </Button>
        ) : null}
        {live ? (
          <Button onClick={() => void stopMeetRecording('user')} size="sm" type="button" variant="outline">
            {r.stop}
          </Button>
        ) : null}
        <Button onClick={() => discardMeetRecording()} size="sm" type="button" variant="ghost">
          {r.discard}
        </Button>
      </div>
      {snapshot.state === 'stopped' && snapshot.playbackUrl ? (
        <audio aria-label={r.playback} className="w-full" controls src={snapshot.playbackUrl} />
      ) : null}
      {!live ? (
        <p className="text-muted-foreground text-xs" data-meet-recording-receipt>
          {snapshot.state === 'stopped'
            ? `${r.receipt(formatMeetDuration(snapshot.elapsedMs), formatMeetBytes(snapshot.bytes))} `
            : ''}
          {stopCause ? r.stopCause[STOP_CAUSE_KEY[stopCause]] : ''}
        </p>
      ) : null}
      <p className="text-muted-foreground text-xs">{r.dismissWarning}</p>
    </section>
  )
}
