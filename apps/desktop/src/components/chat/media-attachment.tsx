import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { ShowInFolder } from '@/components/chat/show-in-folder'
import { TranscriptVideo } from '@/components/chat/transcript-video'
import { useTranscriptOrigin } from '@/hooks/use-local-file'
import { useMediaPlaybackSrc } from '@/hooks/use-media-playback-src'
import { openExternalLink } from '@/lib/external-link'
import { isUserDeviceFile, userDevicePath } from '@/lib/local-file'
import { downloadGatewayMediaFile, isRemoteGateway, mediaExternalUrl, mediaName } from '@/lib/media'

/** Open a transcript file the way the OS would: locally through the system
 *  handler, on a remote gateway by downloading it over the authenticated API.
 *  A preview-rail tab passes its own session, which need not be the focused one. */
export function useOpenMediaFile(path: string, sessionOverride?: string) {
  const view = useSessionView()
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const sessionId = sessionOverride || storedId || runtimeId || ''
  const [openFailed, setOpenFailed] = useState(false)
  const origin = useTranscriptOrigin(sessionOverride)

  const open = () => {
    if (isUserDeviceFile(path, origin)) {
      void userDevicePath(path, origin).then(here => (here ? openExternalLink(here) : openFromAgent()))
    } else {
      openFromAgent()
    }
  }

  const openFromAgent = () => {
    if (window.hermesDesktop && isRemoteGateway()) {
      setOpenFailed(false)
      void downloadGatewayMediaFile(path, sessionId ? { sessionId } : undefined).catch(() => setOpenFailed(true))
    } else {
      // Bare UNC paths (`\\server\share\...`) must reach Electron's local-path
      // opener verbatim; prepending `file://` produces an invalid empty-host URL.
      openExternalLink(path.startsWith('\\\\') ? path : mediaExternalUrl(path))
    }
  }

  return { open, openFailed }
}

export function OpenMediaFailedNote({ name }: { name: string }) {
  return (
    <span className="mt-1 block text-xs text-muted-foreground">
      Couldn&apos;t fetch {name} from the gateway (missing, unreadable, or too large).
    </span>
  )
}

function OpenMediaButton({ kind, path }: { kind: 'audio' | 'video'; path: string }) {
  const { open, openFailed } = useOpenMediaFile(path)

  return (
    <span className="block">
      <button
        className="mt-2 ref text-xs font-medium text-muted-foreground hover:text-foreground"
        onClick={open}
        type="button"
      >
        Open {kind} file
      </button>
      {openFailed && <OpenMediaFailedNote name={mediaName(path)} />}
    </span>
  )
}

export function OpenMediaAttachmentLink({ path }: { path: string }) {
  const { open, openFailed } = useOpenMediaFile(path)
  const name = mediaName(path)

  return (
    <span className="wrap-anywhere">
      <a
        className="ref wrap-anywhere"
        href="#"
        onClick={event => {
          event.preventDefault()
          open()
        }}
      >
        Open {name}
      </a>
      <ShowInFolder className="ms-1 inline-grid align-middle" path={path} />
      {openFailed && <OpenMediaFailedNote name={name} />}
    </span>
  )
}

function MediaName({ name, path }: { name: string; path: string }) {
  return (
    <span className="mb-2 flex min-h-6 items-center gap-2 text-xs font-medium text-muted-foreground">
      <span className="min-w-0 flex-1 truncate">{name}</span>
      <ShowInFolder path={path} />
    </span>
  )
}

/** An audio or video file in the transcript: a player once its source
 *  resolves, an open link while it loads or after it fails. */
export function MediaPlaybackAttachment({ path }: { path: string }) {
  const { failed, kind, onError, onLoadedMetadata, src } = useMediaPlaybackSrc(path)
  const { open, openFailed } = useOpenMediaFile(path)
  const name = mediaName(path)

  if (kind === 'audio' && src) {
    return (
      <span className="my-3 block max-w-md rounded-xl border border-(--ui-stroke-tertiary) bg-muted/35 p-3">
        <MediaName name={name} path={path} />
        <audio
          className="block w-full"
          controls
          onError={onError}
          onLoadedMetadata={onLoadedMetadata}
          preload="metadata"
          src={src}
        />
        {failed && <OpenMediaButton kind="audio" path={path} />}
      </span>
    )
  }

  if (kind === 'video' && src) {
    return (
      <span className="my-3 block max-w-2xl rounded-xl border border-(--ui-stroke-tertiary) bg-muted/35 p-3">
        <MediaName name={name} path={path} />
        <TranscriptVideo
          className="block max-h-112 w-full rounded-lg bg-black"
          controls
          onError={onError}
          onLoadedMetadata={onLoadedMetadata}
          src={src}
        />
        {failed && <OpenMediaButton kind="video" path={path} />}
      </span>
    )
  }

  return (
    <span className="wrap-anywhere">
      <a
        className="ref wrap-anywhere"
        href="#"
        onClick={event => {
          event.preventDefault()
          open()
        }}
      >
        {failed ? `Open ${name}` : `Loading ${name}...`}
      </a>
      <ShowInFolder className="ms-1 inline-grid align-middle" path={path} />
      {openFailed && <OpenMediaFailedNote name={name} />}
    </span>
  )
}
