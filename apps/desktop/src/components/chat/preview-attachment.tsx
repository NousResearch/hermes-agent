import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { sessionFileOwnerScope } from '@/api/client'
import { useSessionView } from '@/app/chat/session-view'
import { useI18n } from '@/i18n'
import { isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { Download, FolderOpen, MonitorPlay } from '@/lib/icons'
import { localPreviewTarget, normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { downloadGatewayMediaFile } from '@/lib/media'
import { previewName } from '@/lib/preview-targets'
import { notifyError } from '@/store/notifications'
import { $previewTabs, closePreviewForSource, openPreview, previewSourceOpenFor } from '@/store/preview'

/** What the Electron main process said about this target's LOCAL filesystem
 * state (#101683). `null` keeps the stock card — remote-backend targets keep
 * Download, and a bridge-less dev server can't classify. */
type LocalTargetState = { path: string; type: 'directory' | 'file' } | { type: 'missing' } | null

type ChatRoute =
  /** The chat's files are on this computer: the Electron host may stat them. */
  | { kind: 'local'; owner: ReturnType<typeof sessionFileOwnerScope> }
  /** Another backend owns the chat: its paths mean nothing on this disk. */
  | { kind: 'remote'; owner: ReturnType<typeof sessionFileOwnerScope> }
  /** The chat is known but its backend is not: act nowhere rather than on the primary's. */
  | { kind: 'unknown' }

/** Where the chat that wrote this link keeps its files, read from THAT chat's owner — never the
 *  focused chat's, and never the window's primary when the owner is unknown. A chat with no id
 *  yet is the window's own draft. */
function chatRoute(sessionId: string): ChatRoute {
  const owner = sessionId ? sessionFileOwnerScope(sessionId) : null

  if (sessionId && !owner) {
    return { kind: 'unknown' }
  }

  const connectionId = owner?.connectionId

  return !isDesktopFsRemoteMode() && (!connectionId || connectionId === LOCAL_CONNECTION_ID)
    ? { kind: 'local', owner }
    : { kind: 'remote', owner }
}

/** A path that only means something against a folder (`src/app.ts`), not a URL, an absolute
 *  POSIX/Windows/UNC path or a home-relative one. */
function isRelativeTarget(target: string): boolean {
  return !/^(?:[a-z][a-z0-9+.-]*:|[\\/]|~)/i.test(target.trim())
}

async function classifyLocalTarget(rawTarget: string, cwd?: string | null): Promise<LocalTargetState> {
  const bridge = window.hermesDesktop

  // Only the Electron host's filesystem is knowable here; a remote backend's
  // paths are not on this machine, so they keep the gateway-backed actions.
  // A relative path with no chat folder would resolve against the app's own
  // working directory: report it missing instead.
  if (!bridge?.normalizePreviewTarget || isDesktopFsRemoteMode()) {
    return null
  }

  if (isRelativeTarget(rawTarget) && !cwd) {
    return { type: 'missing' }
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

export function PreviewAttachment({ target }: { target: string }) {
  const { t } = useI18n()
  // This link lives in one session's transcript; resolve it against THAT
  // session's cwd, not the primary chat's.
  const view = useSessionView()
  const cwd = useStore(view.$cwd)
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const sessionId = storedId || runtimeId || ''
  // Subscribed so the toggle repaints.
  const tabs = useStore($previewTabs)
  const [opening, setOpening] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [downloaded, setDownloaded] = useState(false)
  const [localTarget, setLocalTarget] = useState<LocalTargetState>(null)
  const cwdRef = useRef(cwd)
  const ownerRef = useRef(storedId)
  const mountedRef = useRef(false)
  const requestTokenRef = useRef(0)
  const targetRef = useRef(target)
  const name = previewName(target)
  const route = chatRoute(sessionId)
  const routeKind = route.kind
  // THIS chat's tab for the link (its own or an ownerless pin), never the focused chat's or
  // another chat's pin of the same file.
  const owner = { runtimeId: runtimeId ?? null, sessionId: storedId ?? null }
  const isActive = previewSourceOpenFor(target, owner, tabs)

  cwdRef.current = cwd
  ownerRef.current = storedId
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

  // Classify the target against the local filesystem so the card offers the
  // native action instead of a Download this machine already has (#101683).
  useEffect(() => {
    let current = true
    setLocalTarget(null)

    if (routeKind === 'local') {
      void classifyLocalTarget(target, cwd).then(state => {
        if (current) {
          setLocalTarget(state)
        }
      })
    } else if (routeKind === 'remote' && isRelativeTarget(target) && !cwd) {
      // The owning backend's folder is unknown: the path names no file anywhere.
      setLocalTarget({ type: 'missing' })
    }

    return () => {
      current = false
    }
  }, [cwd, routeKind, target])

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
      closePreviewForSource(target, owner)

      return
    }

    if (route.kind === 'unknown' || (isRelativeTarget(target) && !cwd)) {
      notifyError(new Error(`${target} — ${t.preview.missingTarget}`), t.preview.unavailable)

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
    // The chat this link lives in owns the tab, decided NOW: the resolve is async, and by the time
    // it lands focus may sit on another chat (the default owner would then take it).
    const requestOwner = storedId
    const requestRuntime = runtimeId
    const stale = () =>
      !mountedRef.current ||
      requestTokenRef.current !== requestToken ||
      targetRef.current !== requestTarget ||
      cwdRef.current !== requestCwd ||
      ownerRef.current !== requestOwner

    setOpening(true)

    try {
      // A chat another registry connection owns (from a local window): never stat its path on
      // this disk, where a same-named file would win. The window's own backend keeps the
      // shared resolver, which already ignores this disk's verdict in remote mode.
      const onOtherConnection = route.kind === 'remote' && Boolean(route.owner?.connectionId)

      const preview = onOtherConnection
        ? localPreviewTarget(requestTarget, requestCwd)
        : await normalizeOrLocalPreviewTarget(requestTarget, requestCwd || undefined, { sessionId })

      if (stale()) {
        return
      }

      if (!preview) {
        throw new Error(`Could not open preview target: ${requestTarget}`)
      }

      // `null` stays null: `undefined` would hand the tab to the focused runtime.
      openPreview(preview, requestOwner, requestRuntime)
    } catch (error) {
      if (stale()) {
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
      // The owning chat's backend, never the window's primary when that owner is unknown.
      if (route.kind === 'unknown') {
        throw new Error(`${target} — ${t.preview.missingTarget}`)
      }

      const result = await downloadGatewayMediaFile(
        target,
        sessionId ? { sessionId, ...(route.owner ? { owner: route.owner } : {}) } : undefined
      )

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
