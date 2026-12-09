import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useI18n } from '@/i18n'
import { type DesktopFsSessionScope, isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { Download, FolderOpen, MonitorPlay } from '@/lib/icons'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { downloadGatewayMediaFile, isBlockedRemoteFileMediaPath } from '@/lib/media'
import { previewName } from '@/lib/preview-targets'
import { notifyError } from '@/store/notifications'
import { $previewTabSources, closePreviewForSource, openPreview } from '@/store/preview'
import { $connection } from '@/store/session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from '@/store/session-focus'
import { knownOwnerForSession, ownerConnectionMode, previewScopeForRuntime } from '@/store/session-states'

/** What the Electron main process said about this target's LOCAL filesystem
 * state (#101683). `null` keeps the stock card — remote-backend targets keep
 * Download, and a bridge-less dev server can't classify. */
type LocalTargetState = { path: string; type: 'directory' | 'file' } | { type: 'missing' } | null

async function classifyLocalTarget(
  rawTarget: string,
  cwd?: string | null,
  scope?: DesktopFsSessionScope
): Promise<LocalTargetState> {
  const bridge = window.hermesDesktop

  // Only the Electron host's filesystem is knowable here; a remote backend's
  // paths are not on this machine, so they keep the gateway-backed actions.
  // Never auto-stat remote UNC/SMB or remote-host file:// paths on render.
  if (!bridge?.normalizePreviewTarget || isDesktopFsRemoteMode(scope) || isBlockedRemoteFileMediaPath(rawTarget)) {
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

interface PreviewOwnerContext {
  ownerConnectionId?: string
  ownerMode: 'local' | 'remote' | null
  ownerProfile?: string
}

function resolvePreviewOwnerContext(ownerStoredId: null | string, runtimeId: null | string): PreviewOwnerContext {
  const ownerLookupId =
    runtimeId && knownOwnerForSession(runtimeId) ? runtimeId : ownerStoredId || runtimeId || undefined
  const ownerScope = ownerLookupId ? knownOwnerForSession(ownerLookupId) : undefined
  const ownerProfile = ownerLookupId && ownerScope ? previewScopeForRuntime(ownerLookupId) : undefined
  const ownerConnectionId = ownerScope && typeof ownerScope === 'object' ? ownerScope.connectionId : undefined
  const ownerMode = ownerScope ? ownerConnectionMode(ownerScope) : null

  return { ownerConnectionId, ownerMode, ownerProfile }
}

function buildPreviewFsScope(owner: PreviewOwnerContext, sessionId: string): DesktopFsSessionScope {
  const scopeOwner =
    owner.ownerConnectionId || owner.ownerMode || owner.ownerProfile
      ? {
          ...(owner.ownerConnectionId ? { connectionId: owner.ownerConnectionId } : {}),
          ...(owner.ownerMode ? { mode: owner.ownerMode } : {}),
          ...(owner.ownerProfile ? { profile: owner.ownerProfile } : {})
        }
      : undefined

  return {
    ...(scopeOwner ? { owner: scopeOwner } : {}),
    ...(sessionId ? { sessionId } : {})
  }
}

export function PreviewAttachment({ target }: { target: string }) {
  const { t } = useI18n()
  // This link lives in one session's transcript; resolve and open it against
  // THAT session's cwd and owner scope, not whichever session happens to hold
  // focus (#166225).
  const view = useSessionView()
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const transcriptStoredId = useStore(view.$transcriptStoredId)
  const runtimeId = useStore(view.$runtimeId)
  const ownerStoredId = transcriptStoredId || storedId || null
  const sessionId = ownerStoredId || runtimeId || ''
  const connection = useStore($connection)
  const focusedStoredId = useStore($focusedStoredSessionId)
  const focusedIsTile = useStore($focusedSessionIsTile)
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
  const isFocusedSession =
    ownerStoredId !== null
      ? ownerStoredId === focusedStoredId && (view.kind === 'tile') === focusedIsTile
      : view.kind === 'primary' && !focusedIsTile && focusedStoredId === null
  const isActive = isFocusedSession && openSources.includes(target)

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
  }, [cwd, ownerStoredId, runtimeId, target])

  // Classify the target against the local filesystem so the card offers the
  // native action instead of a Download this machine already has (#101683).
  useEffect(() => {
    let current = true
    setLocalTarget(null)
    const fsScope = buildPreviewFsScope(resolvePreviewOwnerContext(ownerStoredId, runtimeId), sessionId)

    void classifyLocalTarget(target, cwd, fsScope).then(state => {
      if (current) {
        setLocalTarget(state)
      }
    })

    return () => {
      current = false
    }
  }, [connection?.mode, cwd, ownerStoredId, runtimeId, sessionId, target])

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
    const requestOwnerStoredId = ownerStoredId
    const requestRuntimeId = runtimeId
    const requestSessionId = sessionId

    setOpening(true)

    try {
      const ownerContext = resolvePreviewOwnerContext(requestOwnerStoredId, requestRuntimeId)
      const preview = await normalizeOrLocalPreviewTarget(
        requestTarget,
        requestCwd || undefined,
        buildPreviewFsScope(ownerContext, requestSessionId)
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

      openPreview(
        preview,
        requestOwnerStoredId,
        requestRuntimeId,
        ownerContext.ownerProfile,
        ownerContext.ownerConnectionId ?? null
      )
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
      )}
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
