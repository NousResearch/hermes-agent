'use client'

import type { Unstable_DirectiveSegment } from '@assistant-ui/core'
import type { TextMessagePartComponent, TextMessagePartProps } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import type { CSSProperties, FC } from 'react'
import { Fragment, useEffect, useMemo, useRef, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { MediaPlaybackAttachment, OpenMediaFailedNote, useOpenMediaFile } from '@/components/chat/media-attachment'
import { ZoomableImage } from '@/components/chat/zoomable-image'
import { useSeenOnce } from '@/hooks/use-seen-once'
import { extractEmbeddedImages } from '@/lib/embedded-images'
import { downscaleDataUrlForPreview, FALLBACK_PLACEHOLDER } from '@/lib/image-resize'
import {
  defersAutomaticMediaPreview,
  getMediaImageDimensions,
  isBlockedRemoteFileMediaPath,
  type MediaImageDimensions,
  mediaImageKey,
  mediaKind,
  mediaName,
  rememberMediaImageDimensions,
  resolveMediaDisplaySrc
} from '@/lib/media'
import { cn } from '@/lib/utils'
import { $connection } from '@/store/session'

import { DirectiveChip, hermesDirectiveFormatter, SessionRefChip, SlashChip } from './directive-text'
import { unwrapReferenceValue } from './reference-kinds'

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

/**
 * Renders text containing Hermes directives (`@file:...`, `@image:...`) as
 * inline chips. Embedded MEDIA images render below as a thumbnail row.
 */
export function DirectiveContent({ text }: { text: string }) {
  const { cleanedText, images } = useMemo(() => safeEmbeddedImages(text ?? ''), [text])
  const segments = useMemo(() => safeDirectiveSegments(cleanedText), [cleanedText])

  // Media refs render as a block-level row (like embedded base64 images
  // below), not inline mid-text — otherwise a large thumbnail or player gets
  // wedged between words and breaks the text's line flow.
  const mediaSegments = useMemo(
    () =>
      segments.filter(
        (segment): segment is MentionSegment => segment.kind === 'mention' && mentionDisplay(segment) !== 'chip'
      ),
    [segments]
  )

  return (
    <span className="whitespace-pre-line" data-slot="aui_directive-text">
      {segments.map((segment, index) =>
        segment.kind === 'text' ? (
          <Fragment key={`t-${index}`}>{segment.text}</Fragment>
        ) : mentionDisplay(segment) !== 'chip' ? null : segment.type === 'session' ? (
          <SessionRefChip key={`m-${index}-${segment.id}`} label={segment.label} value={segment.id} />
        ) : segment.type === 'skill' ? (
          <SlashChip key={`m-${index}-${segment.id}`} kind="skill" label={segment.label} value={segment.id} />
        ) : segment.type === 'file' ? (
          <FileRefChip id={segment.id} key={`m-${index}-${segment.id}`} label={segment.label} />
        ) : (
          <DirectiveChip id={segment.id} key={`m-${index}-${segment.id}`} label={segment.label} type={segment.type} />
        )
      )}
      {(mediaSegments.length > 0 || images.length > 0) && (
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
      )}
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

/** Prefetch attached images slightly before they scroll into the transcript pane. */
const DIRECTIVE_IMAGE_ROOT_MARGIN = '600px 0px'
const THREAD_VIEWPORT_SELECTOR = '[data-slot="aui_thread-viewport"]'
/** Matches `max-h-48` (12rem) and `MarkdownImageContent`'s cold 4:3 frame. */
const DIRECTIVE_IMAGE_MAX_HEIGHT_PX = 192
const DIRECTIVE_IMAGE_COLD_RATIO = 4 / 3

function directiveImageFrameStyle(dimensions?: MediaImageDimensions): CSSProperties {
  const ratio = dimensions ? dimensions.width / dimensions.height : DIRECTIVE_IMAGE_COLD_RATIO
  const scaledWidth = Math.round(DIRECTIVE_IMAGE_MAX_HEIGHT_PX * ratio)
  const targetWidth = dimensions ? Math.min(dimensions.width, scaledWidth) : scaledWidth

  return {
    aspectRatio: ratio,
    maxHeight: DIRECTIVE_IMAGE_MAX_HEIGHT_PX,
    maxWidth: '100%',
    width: `${targetWidth}px`
  }
}

function createDirectiveImageState(params: {
  geometryKey: string
  id: string
  isUrl: boolean
  stateKey: string
}) {
  return {
    failed: false,
    // Latch the reserved frame for this key's mounted lifetime so loading and
    // decoding an image above the viewport never shifts layout vertically.
    frameStyle: params.isUrl
      ? undefined
      : directiveImageFrameStyle(params.geometryKey ? getMediaImageDimensions(params.geometryKey) : undefined),
    key: params.stateKey,
    // `src` is the bounded thumbnail painted inline; `zoomSrc` is the full-
    // resolution source the lightbox and download use (#93204).
    src: params.isUrl ? params.id : (null as null | string),
    zoomSrc: params.isUrl ? params.id : (null as null | string)
  }
}

function DirectiveImageFigure({
  frameStyle,
  geometryKey,
  label,
  src,
  zoomSrc
}: {
  frameStyle: ReturnType<typeof directiveImageFrameStyle> | undefined
  geometryKey: string
  label: string
  src: string
  zoomSrc: null | string
}) {
  const image = (
    <ZoomableImage
      alt={label}
      buttonClassName={frameStyle ? 'flex h-full w-full items-center' : undefined}
      className={
        frameStyle
          ? 'max-h-full max-w-full rounded-lg border border-(--ui-stroke-tertiary) object-contain'
          : 'max-h-48 max-w-full rounded-lg border border-(--ui-stroke-tertiary) object-contain'
      }
      containerClassName={frameStyle ? 'h-full' : undefined}
      decoding="async"
      draggable={false}
      onLoad={
        geometryKey
          ? event =>
              rememberMediaImageDimensions(geometryKey, event.currentTarget.naturalWidth, event.currentTarget.naturalHeight)
          : undefined
      }
      slot="aui_directive-image"
      src={src}
      zoomSrc={zoomSrc ?? undefined}
    />
  )

  return frameStyle ? (
    <span className="inline-flex max-w-full items-center align-top" style={frameStyle}>
      {image}
    </span>
  ) : (
    image
  )
}

function resolveDirectiveImageOwner(
  rawConnectionId: null | string | undefined,
  rawProfile: null | string | undefined,
  profileOnly: boolean
) {
  const connectionId = profileOnly ? undefined : rawConnectionId?.trim() || undefined
  const profile = rawProfile?.trim() || undefined

  if (!connectionId && !profile) {
    return undefined
  }

  return {
    ...(connectionId ? { connectionId } : {}),
    ...(profile ? { profile } : {})
  }
}

/** Image refs render as a thumbnail rather than a chip — matches how persisted
 * messages render after the backend embeds the data URL, so the UX is stable
 * across initial send and refresh. */
const DirectiveImage: FC<{ id: string; label: string }> = ({ id: refId, label }) => {
  const id = useSessionFilePath(refId)
  const scope = useComposerScope()
  const { connectionId: scopeConnectionId, profile: scopeProfile, profileOnly: rawProfileOnly } = scope
  const connection = useStore($connection)
  const profileOnly = Boolean(rawProfileOnly)
  const owner = useMemo(
    () => resolveDirectiveImageOwner(scopeConnectionId, scopeProfile, profileOnly),
    [profileOnly, scopeConnectionId, scopeProfile]
  )
  const deferRead = defersAutomaticMediaPreview(id, owner)
  // `blob:` joins the direct-URL set: the object URL is already renderer-local
  // (the whole point of the OS-drop preview path), so painting it is free of
  // the IPC read the path branch would issue.
  const isUrl = /^(?:https?|data|blob):/i.test(id)
  const geometryOwner = useMemo(
    () => (profileOnly && scopeConnectionId ? { ...owner, connectionId: scopeConnectionId } : owner),
    [owner, profileOnly, scopeConnectionId]
  )
  const geometryKey = useMemo(
    () => (isUrl || !id ? '' : mediaImageKey(id, connection, geometryOwner)),
    [connection, geometryOwner, id, isUrl]
  )
  const stateKey = isUrl
    ? id
    : JSON.stringify([
        id,
        deferRead,
        owner?.connectionId ?? (owner ? '' : (connection?.connectionId ?? '')),
        owner?.profile ?? (owner ? '' : (connection?.profile ?? '')),
        profileOnly ? (scopeConnectionId ?? connection?.connectionId ?? '') : ''
      ])
  const placeholderRef = useRef<HTMLSpanElement>(null)

  const buildInitialState = () => createDirectiveImageState({ geometryKey, id, isUrl, stateKey })

  const [state, setState] = useState(buildInitialState)

  if (state.key !== stateKey) {
    setState(buildInitialState())
  }

  const { failed, frameStyle, src, zoomSrc } = state
  const needsLoad = !isUrl && Boolean(id) && !deferRead && !src && !failed
  const seen = useSeenOnce(placeholderRef, needsLoad, {
    rootMargin: DIRECTIVE_IMAGE_ROOT_MARGIN,
    rootSelector: THREAD_VIEWPORT_SELECTOR
  })

  useEffect(() => {
    if (!needsLoad || !seen) {
      return
    }

    let alive = true
    const load = window.hermesDesktop ? resolveMediaDisplaySrc(id, owner) : Promise.resolve('')

    void load
      .then(async url => {
        if (!alive) {
          return
        }

        // An unreadable file (moved, pruned, out of reach) falls back to the
        // chip rather than leaving the placeholder pulsing forever.
        if (!url) {
          setState(current => (current.key === stateKey ? { ...current, failed: true } : current))

          return
        }

        const thumbnail = await downscaleDataUrlForPreview(url)

        if (!alive) {
          return
        }

        const inlineSrc = thumbnail && thumbnail !== FALLBACK_PLACEHOLDER ? thumbnail : url
        setState(current => (current.key === stateKey ? { ...current, src: inlineSrc, zoomSrc: url } : current))
      })
      .catch(() => {
        if (alive) {
          setState(current => (current.key === stateKey ? { ...current, failed: true } : current))
        }
      })

    return () => {
      alive = false
    }
  }, [id, needsLoad, owner, seen, stateKey])

  if (failed || deferRead) {
    // The thumbnail's stand-in: an image ref's path is usually a gateway cache path, so name the file.
    return <FileRefChip id={id} label={mediaName(id)} type="image" />
  }

  if (!src) {
    return (
      <span
        aria-hidden
        className={cn(
          'inline-block shrink-0 rounded-lg bg-[color-mix(in_srgb,currentColor_8%,transparent)] align-top',
          seen && 'animate-pulse'
        )}
        data-slot="aui_directive-image-placeholder"
        ref={placeholderRef}
        style={frameStyle}
      />
    )
  }

  return (
    <DirectiveImageFigure frameStyle={frameStyle} geometryKey={geometryKey} label={label} src={src} zoomSrc={zoomSrc} />
  )
}
