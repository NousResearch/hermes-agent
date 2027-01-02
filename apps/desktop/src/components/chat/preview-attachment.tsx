import { withoutLineReference } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { MidiPlayback } from '@/components/chat/midi-playback'
import { useRevealLabel } from '@/components/chat/show-in-folder'
import { useTranscriptOrigin } from '@/hooks/use-local-file'
import { useI18n } from '@/i18n'
import { resolveAgentHostPath } from '@/lib/agent-path'
import { openExternalLink } from '@/lib/external-link'
import { Download, FolderOpen, MonitorPlay } from '@/lib/icons'
import { fileBelongsHere, type FileOrigin, findLocalFile, isUserDeviceFile, settledOrigin } from '@/lib/local-file'
import { localPreviewTarget, normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { deferNetworkPreview, downloadGatewayMediaFile, isFileMediaPath, isRelativeFileLinkTarget } from '@/lib/media'
import { isMidiFile } from '@/lib/preview-file-target'
import { previewName } from '@/lib/preview-targets'
import { notifyError } from '@/store/notifications'
import { $previewTabSources, closePreviewForSource, openPreview } from '@/store/preview'

/** What the Electron main process said about this target's LOCAL filesystem
 * state (#101683). `null` keeps the stock card — remote-backend targets keep
 * Download, and a bridge-less dev server can't classify. */
type LocalTargetState =
  /** `reached`: an agent on another machine put it here, so its gateway cannot preview or download it. */
  { path: string; reached?: boolean; type: 'directory' | 'file' } | { type: 'missing' } | null

async function classifyLocalTarget(rawTarget: string, from: FileOrigin, sessionId: string): Promise<LocalTargetState> {
  const bridge = window.hermesDesktop

  // Only files on this computer are knowable here; another machine's paths keep
  // the gateway-backed actions, unless its agent put the file here itself.
  // As with inline media, defer network shares to an explicit action.
  if (!bridge?.normalizePreviewTarget || deferNetworkPreview(rawTarget)) {
    return null
  }

  const origin = await settledOrigin(from)

  if (!fileBelongsHere(rawTarget, origin)) {
    return null
  }

  if (isUserDeviceFile(rawTarget, origin)) {
    const file = await findLocalFile(rawTarget, origin)

    return file && { path: file.path, reached: true, type: file.directory ? 'directory' : 'file' }
  }

  try {
    const resolved = await bridge.normalizePreviewTarget(rawTarget, origin.cwd || undefined, 'automatic')

    // A deferred automatic probe has no classification. Only a confirmed
    // miss should disable the explicit preview action.
    if (!resolved) {
      return null
    }

    if (resolved.previewKind === 'missing') {
      // A docker agent's container path: the gateway knows the host file behind it (#143098).
      const file = withoutLineReference(rawTarget)

      const hostPath =
        (await resolveAgentHostPath(rawTarget, { sessionId })) ??
        (file && (await resolveAgentHostPath(file, { sessionId })))

      return hostPath ? { path: hostPath, type: 'file' } : { type: 'missing' }
    }

    if (resolved.previewKind === 'directory' && resolved.path) {
      return { path: resolved.path, type: 'directory' }
    }

    if (resolved.kind === 'file' && resolved.path) {
      return { path: resolved.path, type: 'file' }
    }
  } catch {
    // An old Electron build without the normalizer keeps the stock card.
  }

  return null
}

/** The preview pane reads through the chat's gateway, which does not have a file its agent put on
 *  this computer: that one opens in its own app. */
const reachedPath = (target: LocalTargetState) =>
  target?.type === 'file' && target.reached ? target.path : null

function midiPlaybackPath(path: string, cwd: string): string | null {
  if (!isMidiFile(path)) {
    return null
  }

  const resolved = isRelativeFileLinkTarget(path) ? localPreviewTarget(path, cwd)?.path : path
  return resolved && isFileMediaPath(resolved) && !deferNetworkPreview(resolved) ? resolved : null
}

export function PreviewAttachment({ target }: { target: string }) {
  const { t } = useI18n()
  // This link lives in one session's transcript; resolve it against THAT
  // session's cwd, not the primary chat's.
  const view = useSessionView()
  const origin = useTranscriptOrigin()
  const revealLabel = useRevealLabel()
  const busy = useStore(view.$busy)
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const sessionId = storedId || runtimeId || ''
  const openSources = useStore($previewTabSources)
  const [opening, setOpening] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [downloaded, setDownloaded] = useState(false)
  const [localTarget, setLocalTarget] = useState<LocalTargetState>(null)
  const cwdRef = useRef(cwd)
  const mountedRef = useRef(false)
  const requestTokenRef = useRef(0)
  const targetRef = useRef(target)
  const name = previewName(target)
  const isActive = openSources.includes(target)
  const reached = reachedPath(localTarget)

  cwdRef.current = cwd
  targetRef.current = target

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    mountedRef.current = true

    return () => {
      mountedRef.current = false
      requestTokenRef.current += 1
    }
  }, [])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    requestTokenRef.current += 1
    setOpening(false)
    setLocalTarget(null)
  }, [cwd, target])

  // Classify the target against the local filesystem so the card offers the
  // native action instead of a Download this machine already has (#101683).
  useEffect(() => {
    let current = true

    void classifyLocalTarget(target, origin, sessionId).then(state => {
      if (current) {
        setLocalTarget(state)
      }
    })

    return () => {
      current = false
    }
  }, [busy, origin, sessionId, target])

  async function openInFileManager(path: string, directory: boolean) {
    if (opening) {
      return
    }

    setOpening(true)

    try {
      if (directory) {
        const result = await window.hermesDesktop?.openDir?.(path)

        if (!result?.ok) {
          throw new Error(result?.error || `Could not open directory: ${path}`)
        }
      } else {
        const revealed = await window.hermesDesktop?.revealPath?.(path)

        if (revealed === false) {
          throw new Error(`${path} — ${t.fileMenu.revealMissing}`)
        }
      }
    } catch (error) {
      if (mountedRef.current) {
        notifyError(error, t.preview.unavailable)
      }
    } finally {
      if (mountedRef.current) {
        setOpening(false)
      }
    }
  }

  async function togglePreview() {
    if (opening) {
      return
    }

    if (isActive) {
      closePreviewForSource(target)

      return
    }

    // The classifier already knows this path is not on this computer: report
    // instead of running a pipeline that would fabricate a broken tab.
    if (localTarget?.type === 'missing') {
      notifyError(new Error(`${target} — ${t.preview.missingTarget}`), t.preview.unavailable)

      return
    }

    const requestToken = ++requestTokenRef.current
    const requestTarget = target
    const requestCwd = cwd

    setOpening(true)

    try {
      const preview = await normalizeOrLocalPreviewTarget(
        requestTarget,
        requestCwd || undefined,
        { sessionId },
        { includeLocalDirectory: true }
      )

      if (
        !mountedRef.current ||
        requestTokenRef.current !== requestToken ||
        targetRef.current !== requestTarget ||
        cwdRef.current !== requestCwd
      ) {
        return
      }

      if (!preview) {
        throw new Error(`Could not open preview target: ${requestTarget}`)
      }

      if (preview.previewKind === 'directory' && preview.path) {
        await openInFileManager(preview.path, true)

        return
      }

      openPreview(preview)
    } catch (error) {
      if (
        !mountedRef.current ||
        requestTokenRef.current !== requestToken ||
        targetRef.current !== requestTarget ||
        cwdRef.current !== requestCwd
      ) {
        return
      }

      notifyError(error, t.preview.unavailable)
    } finally {
      if (mountedRef.current && requestTokenRef.current === requestToken) {
        setOpening(false)
      }
    }
  }

  async function downloadFile() {
    if (downloading) {
      return
    }

    setDownloading(true)

    try {
      // Works in both modes: the Electron main process fetches the bytes
      // through the session's backend connection (local gateway or remote)
      // and prompts for a save location.
      const result = await downloadGatewayMediaFile(withoutLineReference(target) ?? target, sessionId ? { sessionId } : undefined)

      if (mountedRef.current && result.saved) {
        setDownloaded(true)
        setTimeout(() => mountedRef.current && setDownloaded(false), 2000)
      }
    } catch (error) {
      if (mountedRef.current) {
        notifyError(error, t.fileMenu.downloadFailed, { durationMs: 0 })
      }
    } finally {
      if (mountedRef.current) {
        setDownloading(false)
      }
    }
  }

  // A local directory is not previewable: one native folder action — no
  // Download, no preview button that used to open a broken text tab (#101683).
  if (localTarget?.type === 'directory') {
    return (
      <div className="flex w-full max-w-160 items-center gap-2 rounded-lg border border-(--ui-stroke-tertiary) bg-card/55 px-2.5 py-1.5 text-sm">
        <span className="grid size-6 shrink-0 place-items-center rounded-md bg-muted/55 text-muted-foreground/85">
          <MonitorPlay className="size-3.5" />
        </span>
        <span className="min-w-0 flex-1 truncate text-[0.78rem] font-medium text-foreground/90" title={target}>
          {name}
        </span>
        <button
          className="flex shrink-0 items-center gap-1 rounded-md border border-(--ui-stroke-tertiary) bg-background/40 px-2 py-1 text-[0.7rem] font-medium text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground disabled:opacity-50"
          disabled={opening}
          onClick={() => void openInFileManager(localTarget.path, true)}
          type="button"
        >
          <FolderOpen className="size-3" />
          {t.fileMenu.revealFileManager}
        </button>
      </div>
    )
  }

  const path = localTarget?.type === 'file' ? localTarget.path : target
  const midiPath = reached || localTarget?.type === 'missing' ? null : midiPlaybackPath(path, cwd)

  return (
    <div className={`flex w-full max-w-160 items-center gap-2 rounded-lg border border-(--ui-stroke-tertiary) bg-card/55 px-2.5 py-1.5 text-sm${midiPath ? ' flex-wrap' : ''}`}>
      <span className="grid size-6 shrink-0 place-items-center rounded-md bg-muted/55 text-muted-foreground/85">
        <MonitorPlay className="size-3.5" />
      </span>
      <span className="min-w-0 flex-1 truncate text-[0.78rem] font-medium text-foreground/90" title={target}>
        {name}
      </span>
      {localTarget?.type === 'file' ? (
        // The file already exists on this machine: reveal it in the OS file
        // manager instead of offering to download it again (#101683).
        <button
          className="flex shrink-0 items-center gap-1 rounded-md border border-(--ui-stroke-tertiary) bg-background/40 px-2 py-1 text-[0.7rem] font-medium text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground disabled:opacity-50"
          disabled={opening}
          onClick={() => void openInFileManager(localTarget.path, false)}
          type="button"
        >
          <FolderOpen className="size-3" />
          {revealLabel}
        </button>
      ) : (
        <button
          aria-label={t.fileMenu.download}
          className="flex shrink-0 items-center gap-1 rounded-md border border-(--ui-stroke-tertiary) bg-background/40 px-2 py-1 text-[0.7rem] font-medium text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground disabled:opacity-50"
          disabled={downloading}
          onClick={() => void downloadFile()}
          type="button"
        >
          <Download className="size-3" />
          {downloaded ? t.fileMenu.downloadSaved : t.fileMenu.download}
        </button>
      )}
      {reached ? (
        <button
          className="shrink-0 rounded-md border border-(--ui-stroke-tertiary) bg-background/40 px-2 py-1 text-[0.7rem] font-medium text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground"
          onClick={() => openExternalLink(reached)}
          type="button"
        >
          {t.artifactCard.open}
        </button>
      ) : (
        <button
          className="shrink-0 rounded-md border border-(--ui-stroke-tertiary) bg-background/40 px-2 py-1 text-[0.7rem] font-medium text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground disabled:opacity-50"
          disabled={opening}
          onClick={() => void togglePreview()}
          type="button"
        >
          {opening
            ? t.preview.opening
            : localTarget?.type === 'missing'
              ? t.preview.unavailable
              : isActive
                ? t.preview.hide
                : t.preview.openPreview}
        </button>
      )}
      {midiPath && <MidiPlayback path={midiPath} />}
    </div>
  )
}
