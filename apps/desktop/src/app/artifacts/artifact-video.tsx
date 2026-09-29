import { useEffect, useRef, useState } from 'react'

import { TranscriptVideo } from '@/components/chat/transcript-video'
import { resolveMediaPlaybackSrc } from '@/lib/media'

/** Rendered clips often open on a black frame: the still is one second in, or halfway through a shorter clip. */
const POSTER_SECONDS = 1

interface ArtifactVideoProps {
  className?: string
  connectionId?: string
  onError: () => void
  profile?: string
  sessionId: string
  value: string
}

/** A clip as a playable tile, in classic's Artifacts grid and the redesign's Library. */
export function ArtifactVideo({ className, connectionId, onError, profile, sessionId, value }: ArtifactVideoProps) {
  const [src, setSrc] = useState('')
  const poster = useRef(0)
  const failed = useRef(onError)
  failed.current = onError

  useEffect(() => {
    let live = true

    setSrc('')
    resolveMediaPlaybackSrc(value, { connectionId, profile }, sessionId).then(
      // The fragment keeps this tile's remembered position apart from the chat player's.
      next => live && setSrc(`${next}#tile`),
      () => live && failed.current()
    )

    return () => {
      live = false
    }
  }, [connectionId, profile, sessionId, value])

  return src ? (
    <TranscriptVideo
      className={className}
      controls
      muted
      onError={onError}
      onLoadedMetadata={({ currentTarget: video }) => {
        poster.current = Number.isFinite(video.duration) ? Math.min(POSTER_SECONDS, video.duration / 2) : 0

        if (video.currentTime === 0) {
          video.currentTime = poster.current
        }
      }}
      onPlay={({ currentTarget: video }) => {
        // The still is not a position to resume from: the first play starts the clip at its beginning.
        if (poster.current && Math.abs(video.currentTime - poster.current) < 0.05) {
          video.currentTime = 0
        }

        poster.current = 0
      }}
      preload="metadata"
      src={src}
    />
  ) : null
}
