import { Button, cn, Codicon, GHOST_ICON_BTN, randomUuid, Tip } from '@hermes/plugin-sdk'
import { type Ref, useImperativeHandle, useLayoutEffect, useRef, useState } from 'react'

import { downloadCanonicalAttachment } from './canonical-attachment-download'
import { useCanonicalGroupLabels } from './canonical-group-labels'
import { type CanonicalGroupBinding, canonicalGroupRequest } from './canonical-groups'
import { ROOM_COMPOSER_AREAS } from './group-room-ui'

export interface CanonicalGroupAttachment { attachment_id?: string; event_id?: string; kind: string; name: string; mime: string; size?: number }
type Attachment = CanonicalGroupAttachment
interface DownloadedAttachment extends Attachment { data_base64: string }
export interface CanonicalGroupUploader { upload: (files: File[]) => void }

export async function fetchCanonicalGroupAttachment(binding: CanonicalGroupBinding, eventId: string, attachmentId: string) {
  const result = await canonicalGroupRequest<DownloadedAttachment>(binding, 'groups.attachment.download', {
    room_id: binding.roomId, event_id: eventId, attachment_id: attachmentId
  })

  return { name: result.name, mime: result.mime, bytes: Uint8Array.from(atob(result.data_base64), char => char.charCodeAt(0)) }
}

function kindFor(file: File): string {
  if (file.type.startsWith('image/')) {return 'image'}

  if (file.type === 'application/pdf') {return 'pdf'}

  return 'file'
}

const playableMedia = new Map<string, 'audio' | 'video'>([
  ['audio/mpeg', 'audio'], ['audio/wav', 'audio'], ['audio/x-wav', 'audio'], ['audio/wave', 'audio'],
  ['video/mp4', 'video'], ['video/webm', 'video']
])
const mediaType = (mime: string) => mime.trim().toLowerCase()

function RoomMediaPreview({ attachment, binding, disabled }: {
  attachment: Attachment; binding: CanonicalGroupBinding; disabled: boolean
}) {
  const labels = useCanonicalGroupLabels()
  // The download RPC has no cancellation primitive. This controller only marks
  // an attempt stale; the post-await guard drops a superseded response.
  const signal = useRef<AbortController | null>(null)
  const blobUrl = useRef<string | null>(null)
  const [source, setSource] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState(false)
  const mime = mediaType(attachment.mime)
  const control = playableMedia.get(mime)

  function release() {
    if (blobUrl.current) { URL.revokeObjectURL(blobUrl.current); blobUrl.current = null }
  }

  useLayoutEffect(() => {
    const controller = new AbortController()
    signal.current = controller
    setSource(null); setLoading(false); setFailed(false)
    if (disabled) { controller.abort() }
    // Abort only clears this mount's stale-result guard; the RPC itself is not cancellable.
    return () => { controller.abort(); release() }
  }, [disabled])

  async function open() {
    const attempt = signal.current?.signal
    if (!attempt || attempt.aborted || loading || source || !attachment.event_id || !attachment.attachment_id) {return}
    setLoading(true); setFailed(false)
    try {
      const result = await fetchCanonicalGroupAttachment(binding, attachment.event_id, attachment.attachment_id)
      if (attempt.aborted) {return}
      if (mediaType(result.mime) !== mime || !result.bytes.byteLength) { throw new Error('Unexpected media response') }
      const url = URL.createObjectURL(new Blob([result.bytes], { type: mime }))
      blobUrl.current = url
      setSource(url)
    } catch {
      if (!attempt.aborted) { setFailed(true) }
    } finally {
      if (!attempt.aborted) { setLoading(false) }
    }
  }

  function close() { release(); setSource(null) }
  function playbackFailed() { close(); setFailed(true) }

  return <>
    <Button aria-busy={loading} aria-label={`${source ? labels.close : labels.playAttachment}: ${attachment.name}`}
      disabled={disabled || loading} onClick={() => source ? close() : void open()} size="xs" type="button" variant="ghost">
      {source ? labels.close : labels.playAttachment}
    </Button>
    {source && control === 'audio' && <audio aria-label={attachment.name} className="w-full" controls onError={playbackFailed} preload="metadata" src={source} />}
    {source && control === 'video' && <video aria-label={attachment.name} className="max-h-96 w-full rounded" controls onError={playbackFailed} playsInline preload="metadata" src={source} />}
    {failed && <span className="basis-full text-destructive" role="alert">{labels.mediaPreviewFailed}</span>}
  </>
}

export function CanonicalGroupAttachments({ binding, attachments, onChange, onUploadingChange, disabled, readOnly = false,
  uploads = true, downloads = true, ref }: {
  binding: CanonicalGroupBinding
  attachments: Attachment[]
  disabled: boolean
  /** Whether the room's gateway lists groups.attachment.upload / groups.attachment.download. */
  uploads?: boolean
  downloads?: boolean
  // C21: the form holds Send while a selected file's manifest is not committed yet.
  onUploadingChange?: (uploading: boolean) => void
  // Paste and drop in the composer reuse this upload path.
  ref?: Ref<CanonicalGroupUploader>
} & ({ readOnly: true; onChange?: never } | { readOnly?: false; onChange: (attachments: Attachment[]) => void })) {
  const labels = useCanonicalGroupLabels()
  const input = useRef<HTMLInputElement>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const lifetime = useRef<AbortController | null>(null)
  // Files still to upload in the running batch; a paste or drop during it joins instead of being lost.
  const queued = useRef<File[] | null>(null)

  useLayoutEffect(() => {
    const controller = new AbortController()
    lifetime.current = controller

    if (disabled) {controller.abort()}
    setBusy(false)

    return () => controller.abort()
  }, [binding.connectionId, binding.profile, binding.roomId, disabled, readOnly])

  useImperativeHandle(ref, () => ({ upload: files => void upload(files) }))

  async function upload(files: File[]) {
    if (readOnly) {return}

    if (queued.current) {
      queued.current.push(...files)

      return
    }

    const pending = [...files]
    queued.current = pending
    setBusy(true); setError(''); onUploadingChange?.(true)
    let next = attachments

    try { for (let file = pending.shift(); file; file = pending.shift()) {
      const data = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader()
        reader.onload = () => resolve(String(reader.result).split(',', 2)[1])
        reader.onerror = () => reject(reader.error ?? new Error(labels.uploadFailed))
        reader.readAsDataURL(file)
      })

      const result = await canonicalGroupRequest<Attachment>(binding, 'groups.attachment.upload', {
        room_id: binding.roomId, upload_id: randomUuid(), kind: kindFor(file), name: file.name,
        mime: file.type || 'application/octet-stream', data_base64: data
      })

      // Upload receipts include storage metadata; Send accepts only the manifest.
      const { attachment_id, kind, name, mime, size } = result
      next = [...next, { attachment_id, kind, name, mime, size }]
      onChange?.(next)
    } } catch (e) { setError(e instanceof Error ? e.message : String(e)) }
    finally { queued.current = null; setBusy(false); onUploadingChange?.(false) }
  }

  async function download(attachment: Attachment) {
    const signal = lifetime.current?.signal

    if (!signal || signal.aborted || !attachment.attachment_id || !attachment.event_id) {return}
    setBusy(true); setError('')

    try {
      const result = await fetchCanonicalGroupAttachment(binding, attachment.event_id, attachment.attachment_id)

      if (signal.aborted) {return}
      downloadCanonicalAttachment(result.bytes, result.name, result.mime, signal)
    } catch (e) { if (!signal.aborted) {setError(e instanceof Error ? e.message : String(e))} }
    finally { if (!signal.aborted) {setBusy(false)} }
  }

  const chips = (attachments.length > 0 || error) && <div className={cn('flex flex-wrap items-center gap-1.5', !readOnly && ROOM_COMPOSER_AREAS.files, readOnly && 'mt-1')} data-room-files={!readOnly ? '' : undefined}>
    {attachments.map(a => <span className="inline-flex min-w-0 flex-wrap items-center gap-1 rounded-md border border-(--ui-stroke-tertiary) py-0.5 pl-1.5 pr-0.5 text-[0.6875rem] text-(--ui-text-secondary)" key={a.attachment_id ?? a.name}>
      <Codicon className="shrink-0 text-(--ui-text-tertiary)" name={a.kind === 'image' ? 'file-media' : a.kind === 'pdf' ? 'file-pdf' : 'file'} />
      <span className="max-w-48 truncate">{a.name}</span>
      <Tip label={labels.download}>
        <Button aria-label={labels.download} disabled={disabled || busy || !downloads} onClick={() => void download(a)} size="icon-xs" type="button" variant="ghost"><Codicon name="cloud-download" /></Button>
      </Tip>
      {readOnly && a.kind === 'file' && a.attachment_id && a.event_id && playableMedia.has(mediaType(a.mime)) &&
        <RoomMediaPreview attachment={a} binding={binding} disabled={disabled || !downloads}
          key={JSON.stringify([binding.connectionId, binding.profile, binding.roomId, a.event_id, a.attachment_id, a.mime])} />}
      {!readOnly && <Tip label={labels.removeAttachment}>
        <Button aria-label={labels.removeAttachment} disabled={disabled || busy} onClick={() => onChange?.(attachments.filter(item => item !== a))} size="icon-xs" type="button" variant="ghost"><Codicon name="close" /></Button>
      </Tip>}
    </span>)}
    {error && <span className="text-[0.6875rem] text-destructive" role="alert">{labels.uploadFailed}: {error}</span>}
  </div>

  if (readOnly) {return chips || null}

  return <>
    {uploads && <><input hidden multiple onChange={e => {
      // Snapshot before clearing the input: resetting `value` empties the live
      // FileList that the async upload still reads.
      const files = Array.from(e.target.files || [])

      if (files.length) {void upload(files)}
      e.currentTarget.value = '' }} ref={input} type="file" />
    <Tip label={labels.attachFiles}>
      <Button aria-label={labels.attachFiles} className={cn(GHOST_ICON_BTN, ROOM_COMPOSER_AREAS.button)} disabled={disabled || busy} onClick={() => input.current?.click()} size="icon" type="button" variant="ghost">
        <Codicon name="add" size="0.875rem" />
      </Button>
    </Tip></>}
    {chips}
  </>
}
