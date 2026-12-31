'use client'

import type { Unstable_DirectiveSegment } from '@assistant-ui/core'
import type { TextMessagePartComponent, TextMessagePartProps } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import type { FC, ReactNode } from 'react'
import { Fragment, useEffect, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useTranscriptOwner } from '@/app/chat/use-transcript-owner'
import { MediaPlaybackAttachment, OpenMediaFailedNote, useOpenMediaFile } from '@/components/chat/media-attachment'
import { ZoomableImage } from '@/components/chat/zoomable-image'
import { isReadFileErrorResult } from '@/lib/desktop-fs'
import { extractEmbeddedImages } from '@/lib/embedded-images'
import { downscaleDataUrlForPreview, FALLBACK_PLACEHOLDER } from '@/lib/image-resize'
import { deferNetworkPreview, gatewayMediaDataUrl, isBlockedRemoteFileMediaPath, isRemoteGateway, mediaKind, mediaName } from '@/lib/media'

import { DirectiveChip, hermesDirectiveFormatter, SessionRefChip, SlashChip } from './directive-text'
import { referenceFileName, unwrapReferenceValue } from './reference-kinds'

/*
 * The sent-message renderer for directive text. It lives apart from the
 * directive formatter because it reads the session view (cwd, session id) to
 * open and play attachments, and `lib/` imports the formatter: keeping the two
 * in one module made the session stores import themselves.
 */

function safeEmbeddedImages(text: string) {
  try {
    return extractEmbeddedImages(text)
  } catch {
    return { cleanedText: text, images: [] as string[] }
  }
}

function safeDirectiveSegments(text: string): Unstable_DirectiveSegment[] {
  try {
    return [...hermesDirectiveFormatter.parse(text)]
  } catch {
    return [{ kind: 'text', text }]
  }
}

type MentionSegment = Extract<Unstable_DirectiveSegment, { kind: 'mention' }>

/** How a sent reference shows in the transcript. An attached picture, clip or
 *  recording is the thing itself, whichever ref kind carried it: the composer
 *  sends a picked image as `@image:`, but a file-picker image, a video or an
 *  audio clip arrives as `@file:`, and a chip naming it was a dead end. */
function mentionDisplay({ id, type }: { id: string; type: string }): 'chip' | 'image' | 'playback' {
  if (type === 'image') {
    return 'image'
  }

  // UNC / remote-host paths are never auto-read on render (silent SMB auth); they stay a chip.
  if (type !== 'file' || isBlockedRemoteFileMediaPath(id)) {
    return 'chip'
  }

  const kind = mediaKind(id)

  return kind === 'image' ? 'image' : kind === 'audio' || kind === 'video' ? 'playback' : 'chip'
}

/** Whether an attachment ref renders as a picture or player rather than a chip. A file-only turn
 *  puts its chips inside the bubble's edit button, so media refs keep the row under it instead. */
export function isMediaAttachmentRef(ref: string): boolean {
  const match = /^@(file|image):(.+)$/.exec(ref.trim())

  return Boolean(match) && mentionDisplay({ id: unwrapReferenceValue(match![2]), type: match![1] }) !== 'chip'
}

const ABSOLUTE_PATH_RE = /^(?:[a-z][a-z\d+.-]*:|\/|~|[a-z]:[\\/]|\\\\)/i

/** `file.attach` refs are workspace-relative when the file sits inside the
 *  session's cwd; resolve them there before reading or opening them. */
function useSessionFilePath(path: string): string {
  const cwd = useStore(useSessionView().$cwd)

  if (!path || ABSOLUTE_PATH_RE.test(path) || !cwd) {
    return path
  }

  return `${cwd.replace(/[\\/]+$/, '')}/${path.replace(/^\.\//, '')}`
}

/** A session chip opens on the backend of the chat it is written in. */
function MessageSessionRefChip({ label, value }: { label?: string; value: string }) {
  return <SessionRefChip label={label} source={useTranscriptOwner()} value={value} />
}

/** Splits text into its chip/text body and its media row: the refs that render
 *  as a photo or player rather than a chip. The two are separable because a
 *  user bubble's media must render OUTSIDE its edit button (a thumbnail inside
 *  it would open the editor instead of the photo). */
export function splitDirectiveContent(text: string): { media: ReactNode; segments: Unstable_DirectiveSegment[] } {
  const { cleanedText, images } = safeEmbeddedImages(text)
  const segments = safeDirectiveSegments(cleanedText)

  // Media refs render as a block-level row (like embedded base64 images
  // below), not inline mid-text — otherwise a large thumbnail or player gets
  // wedged between words and breaks the text's line flow.
  const mediaSegments = segments.filter(
    (segment): segment is MentionSegment => segment.kind === 'mention' && mentionDisplay(segment) !== 'chip'
  )

  const media =
    mediaSegments.length > 0 || images.length > 0 ? (
      <span className="mt-2 flex flex-wrap gap-2" data-slot="aui_embedded-images">
        {mediaSegments.map((segment, index) =>
          mentionDisplay(segment) === 'image' ? (
            <DirectiveImage id={segment.id} key={`img-ref-${index}-${segment.id}`} label={segment.label} />
          ) : (
            <DirectivePlayback id={segment.id} key={`media-ref-${index}-${segment.id}`} />
          )
        )}
        {images.map((src, index) => (
          <ZoomableImage
            alt=""
            className="max-h-48 max-w-full rounded-lg border border-(--ui-stroke-tertiary) object-contain"
            draggable={false}
            key={`img-${index}`}
            slot="aui_embedded-image"
            src={src}
          />
        ))}
      </span>
    ) : null

  return { media, segments }
}

/**
 * Renders text containing Hermes directives (`@file:...`, `@image:...`) as
 * inline chips; file and folder chips show the name, with the full path on hover
 * and as the click target. Embedded MEDIA images render below as a thumbnail row.
 */
export function DirectiveContent({ text }: { text: string }) {
  const { media, segments } = useMemo(() => splitDirectiveContent(text ?? ''), [text])

  return <DirectiveBody segments={segments}>{media}</DirectiveBody>
}

/** The chip/text body of directive content, with its media row appended last. */
export function DirectiveBody({ children, segments }: { children?: ReactNode; segments: Unstable_DirectiveSegment[] }) {
  return (
    <span className="whitespace-pre-line" data-slot="aui_directive-text">
      {segments.map((segment, index) =>
        segment.kind === 'text' ? (
          <Fragment key={`t-${index}`}>{segment.text}</Fragment>
        ) : mentionDisplay(segment) !== 'chip' ? null : segment.type === 'session' ? (
          <MessageSessionRefChip key={`m-${index}-${segment.id}`} label={segment.label} value={segment.id} />
        ) : segment.type === 'skill' ? (
          <SlashChip key={`m-${index}-${segment.id}`} kind="skill" label={segment.label} value={segment.id} />
        ) : segment.type === 'file' ? (
          <FileRefChip id={segment.id} key={`m-${index}-${segment.id}`} label={referenceFileName(segment.id)} />
        ) : (
          <DirectiveChip
            id={segment.id}
            key={`m-${index}-${segment.id}`}
            label={segment.type === 'folder' ? referenceFileName(segment.id) : segment.label}
            type={segment.type}
          />
        )
      )}
      {children}
    </span>
  )
}

const DirectivePlayback: FC<{ id: string }> = ({ id }) => <MediaPlaybackAttachment path={useSessionFilePath(id)} />

/** A sent file reference: clicking it opens the file (the system handler
 *  locally, a download from a remote gateway), like a MEDIA file link. */
const FileRefChip: FC<{ id: string; label: string; type?: string }> = ({ id, label, type = 'file' }) => {
  const path = useSessionFilePath(id)
  const { open, openFailed } = useOpenMediaFile(path)

  return (
    <>
      <DirectiveChip id={id} label={label} nested onClick={open} type={type} />
      {openFailed && <OpenMediaFailedNote name={label} />}
    </>
  )
}

/** assistant-ui adapter: same renderer, exposed as a TextMessagePartComponent. */
export const DirectiveText: TextMessagePartComponent = ({ text }: TextMessagePartProps) => (
  <DirectiveContent text={text ?? ''} />
)

/** Image refs render as a thumbnail rather than a chip — matches how persisted
 * messages render after the backend embeds the data URL, so the UX is stable
 * across initial send and refresh. */
const DirectiveImage: FC<{ id: string; label: string }> = ({ id: refId, label }) => {
  const id = useSessionFilePath(refId)
  const deferRead = !isRemoteGateway() && deferNetworkPreview(id)
  // `blob:` joins the direct-URL set: the object URL is already renderer-local
  // (the whole point of the OS-drop preview path), so painting it is free of
  // the IPC read the path branch would issue.
  const isUrl = /^(?:https?|data|blob):/i.test(id)
  // `src` is the bounded thumbnail painted inline; `zoomSrc` is the full-
  // resolution source the lightbox and download use. Keeping inline bounded is
  // what lets the in-flight bubble render an `@image:<path>` ref without the
  // multi-image paint freeze the 512px cap exists to prevent (#93204).
  const [src, setSrc] = useState<string | null>(isUrl ? id : null)
  const [zoomSrc, setZoomSrc] = useState<string | null>(isUrl ? id : null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (isUrl || !id || deferRead) {
      return
    }

    let alive = true

    // Remote gateway: the image lives on the gateway's disk, not ours — fetch
    // it over the authenticated API. Local: read it straight off this disk.
    const load =
      window.hermesDesktop && isRemoteGateway()
        ? gatewayMediaDataUrl(id)
        : window.hermesDesktop?.readFileDataUrl(id, 'automatic')

    void Promise.resolve(load)
      .then(async url => {
        if (!alive) {
          return
        }

        // An unreadable file (moved, pruned, out of reach) falls back to the
        // chip rather than leaving the placeholder pulsing forever.
        if (isReadFileErrorResult(url) || !url) {
          setFailed(true)

          return
        }

        // Full resolution powers the click-to-zoom lightbox and Save; the inline
        // <img> gets a bounded thumbnail so a turn full of screenshots does not
        // hand Chromium multi-MB paint sources.
        setZoomSrc(url)
        const thumbnail = await downscaleDataUrlForPreview(url)

        if (!alive) {
          return
        }

        setSrc(thumbnail && thumbnail !== FALLBACK_PLACEHOLDER ? thumbnail : url)
      })
      .catch(() => alive && setFailed(true))

    return () => {
      alive = false
    }
  }, [deferRead, id, isUrl])

  if (failed || deferRead) {
    // The thumbnail's stand-in: an image ref's path is usually a gateway cache path, so name the file.
    return <FileRefChip id={id} label={mediaName(id)} type="image" />
  }

  if (!src) {
    return (
      <span
        aria-hidden
        className="inline-block size-12 shrink-0 animate-pulse rounded-md bg-[color-mix(in_srgb,currentColor_8%,transparent)]"
      />
    )
  }

  return (
    <ZoomableImage
      alt={label}
      className="max-h-48 max-w-full rounded-lg border border-(--ui-stroke-tertiary) object-contain"
      draggable={false}
      slot="aui_directive-image"
      src={src}
      zoomSrc={zoomSrc ?? undefined}
    />
  )
}
