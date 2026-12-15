import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { getApiRequestConnection } from '@/api/client'
import { useSessionView } from '@/app/chat/session-view'
import { useI18n } from '@/i18n'
import { desktopFsCacheKey, desktopFsProfile, isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { Download, FolderOpen, MonitorPlay } from '@/lib/icons'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { downloadGatewayMediaFile } from '@/lib/media'
import { previewName } from '@/lib/preview-targets'
import { primaryConnectionForProfile } from '@/store/gateway-shared-route'
import { notifyError } from '@/store/notifications'
import { $previewTabSources, closePreviewForSource, openPreview } from '@/store/preview'
import { assertSessionOwnerResolved, SessionOwnerResolutionError } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

/** What the Electron main process said about this target's LOCAL filesystem
 * state (#101683). `null` keeps the stock card — remote-backend targets keep
 * Download, and a bridge-less dev server can't classify. */
type LocalTargetState = { path: string; type: 'directory' | 'file' } | { type: 'missing' } | null

async function classifyLocalTarget(rawTarget: string, cwd?: string | null): Promise<LocalTargetState> {
  const bridge = window.hermesDesktop

  // Only the Electron host's filesystem is knowable here; a remote backend's
  // paths are not on this machine, so they keep the gateway-backed actions.
  if (!bridge?.normalizePreviewTarget || isDesktopFsRemoteMode()) {
    return null
  }

  try {
    const resolved = await bridge.normalizePreviewTarget(rawTarget, cwd || undefined)

    if (!resolved || resolved.previewKind === 'missing') {
      return { type: 'missing' }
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

function documentPreviewOwner(storedId: string | null, runtimeId: string | null) {
  const sessionId = storedId || runtimeId
  const storedOwner = knownOwnerForSession(storedId)
  const owner = isSessionOwnerRoute(storedOwner) ? storedOwner : (knownOwnerForSession(runtimeId) ?? storedOwner)
  assertSessionOwnerResolved(owner, { method: 'preview.open', sessionId })
  const route = isSessionOwnerRoute(owner) ? owner : undefined
  const profile = route?.profile ?? (typeof owner === 'string' ? owner : desktopFsProfile())
  // A history row may only name a profile. It belongs to that profile's
  // primary, even when the foreground gateway serves a profile of the same name.
  const primary = typeof owner === 'string' ? primaryConnectionForProfile(owner) : null
  const active = getApiRequestConnection()
  if (typeof owner === 'string' && !primary && active && active !== LOCAL_CONNECTION_ID) {
    throw new SessionOwnerResolutionError(sessionId ?? '', 'preview.open')
  }
  const fallbackConnection = isDesktopFsRemoteMode() ? undefined : LOCAL_CONNECTION_ID
  const connectionId = route?.connectionId ?? primary ?? active ?? fallbackConnection
  return {
    connectionId,
    profile,
    scope: { owner: { connectionId, profile: route?.targetProfile ?? profile ?? 'default' }, sessionId }
  }
}

interface PreviewAttachmentProps {
  document?: boolean
  target: string
}

export function PreviewAttachment({ document = false, target }: PreviewAttachmentProps) {
  const { t } = useI18n()
  // This link lives in one session's transcript; resolve it against THAT
  // session's cwd, not the primary chat's.
  const view = useSessionView()
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const transcriptId = useStore(view.$transcriptStoredId)
  const runtimeId = useStore(view.$runtimeId)
  const sessionId = storedId || runtimeId || ''
  const openSources = useStore($previewTabSources)
  const [opening, setOpening] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [downloaded, setDownloaded] = useState(false)
  const [localTarget, setLocalTarget] = useState<LocalTargetState>(null)
  const mountedRef = useRef(false)
  const requestTokenRef = useRef(0)
  const targetRef = useRef(target)
  const name = previewName(target)
  const isActive = !document && openSources.includes(target)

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
  }, [cwd, target])

  // Classify explicit attachments for the native file manager action. Automatic
  // cards wait for the user to open them before touching the file.
  useEffect(() => {
    if (document) {
      return
    }
    let current = true
    setLocalTarget(null)

    void classifyLocalTarget(target, cwd).then(state => {
      if (current) {
        setLocalTarget(state)
      }
    })

    return () => {
      current = false
    }
  }, [cwd, document, target])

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

  function isCurrentPreviewRequest(requestToken: number, requestConnection: string | null): boolean {
    return (
      mountedRef.current &&
      requestTokenRef.current === requestToken &&
      targetRef.current === target &&
      view.$cwd.get() === cwd &&
      view.$storedId.get() === storedId &&
      view.$transcriptStoredId.get() === transcriptId &&
      view.$runtimeId.get() === runtimeId &&
      (!requestConnection || desktopFsCacheKey() === requestConnection)
    )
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
    const connection = document ? desktopFsCacheKey() : null

    setOpening(true)

    try {
      if (document && transcriptId && storedId && transcriptId !== storedId) {
        return
      }
      const requestedOwner = transcriptId || storedId
      const owner = document ? documentPreviewOwner(requestedOwner, runtimeId) : null
      const preview = await normalizeOrLocalPreviewTarget(target, cwd || undefined, owner?.scope ?? { sessionId })

      if (!isCurrentPreviewRequest(requestToken, connection)) {
        return
      }
      if (!preview) {
        throw new Error(`Could not open preview target: ${target}`)
      }

      if (owner) {
        openPreview(
          { ...preview, documentScope: owner.scope },
          requestedOwner,
          runtimeId,
          owner.profile,
          owner.connectionId
        )
      } else {
        openPreview(preview)
      }
    } catch (error) {
      if (isCurrentPreviewRequest(requestToken, connection)) {
        notifyError(error, t.preview.unavailable)
      }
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
      const result = await downloadGatewayMediaFile(target, sessionId ? { sessionId } : undefined)

      if (mountedRef.current && result.saved) {
        setDownloaded(true)
        setTimeout(() => mountedRef.current && setDownloaded(false), 2000)
      }
    } catch (error) {
      if (mountedRef.current) {
        notifyError(error, t.fileMenu.downloadFailed)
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

  return (
    <div className="flex w-full max-w-160 items-center gap-2 rounded-lg border border-(--ui-stroke-tertiary) bg-card/55 px-2.5 py-1.5 text-sm">
      <span className="grid size-6 shrink-0 place-items-center rounded-md bg-muted/55 text-muted-foreground/85">
        <MonitorPlay className="size-3.5" />
      </span>
      <span className="min-w-0 flex-1 truncate text-[0.78rem] font-medium text-foreground/90" title={target}>
        {name}
      </span>
      {!document &&
        (localTarget?.type === 'file' ? (
          // The file already exists on this machine: reveal it in the OS file
          // manager instead of offering to download it again (#101683).
          <button
            className="flex shrink-0 items-center gap-1 rounded-md border border-(--ui-stroke-tertiary) bg-background/40 px-2 py-1 text-[0.7rem] font-medium text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground disabled:opacity-50"
            disabled={opening}
            onClick={() => void openInFileManager(localTarget.path, false)}
            type="button"
          >
            <FolderOpen className="size-3" />
            {t.fileMenu.revealFileManager}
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
        ))}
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
    </div>
  )
}
