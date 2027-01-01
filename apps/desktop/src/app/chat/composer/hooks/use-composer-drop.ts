import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { type DragEvent as ReactDragEvent, useEffectEvent, useLayoutEffect, useRef, useState } from 'react'

import { draftTarget, dropLibraryPicks, type LibraryPick } from '@/app/library/library-attach'
import { libraryDrag } from '@/app/library/library-drag'
import { connectionAuthorityKey } from '@/app/session/hooks/use-prompt-actions/submission-destination'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { $activeGatewayRoute } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { $connection, $selectedStoredSessionId, $terminalBackend } from '@/store/session'
import { isSessionRemote } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'
import { windowProfileOverride } from '@/store/windows'

import {
  clipboardFileDrops,
  type DroppedFile,
  extractDroppedFiles,
  HERMES_PATHS_MIME,
  type OsDropStagingContext,
  partitionDroppedFiles
} from '../../hooks/use-composer-actions'
import { onComposerFilePaste } from '../focus'
import { dragHasAttachments, droppedFileInlineRefs, type InlineRefInput } from '../inline-refs'
import { useComposerScope, useComposerSurfaceId } from '../scope'
import type { ChatBarProps } from '../types'

const carriesAttachments = (transfer: DataTransfer) =>
  Boolean(libraryDrag(transfer)) || dragHasAttachments(transfer, HERMES_PATHS_MIME)

function droppedCandidates(transfer: DataTransfer): DroppedFile[] {
  const library = libraryDrag(transfer)

  return library ? [{ library, path: '' }] : extractDroppedFiles(transfer)
}

interface UseComposerDropArgs {
  cwd: ChatBarProps['cwd']
  fileGeneration?: { current: { pendingPastes: number } }
  inputDisabled: boolean
  insertInlineRefs: (refs: InlineRefInput[]) => boolean
  onAttachDroppedItems: ChatBarProps['onAttachDroppedItems']
  queueEntryId: string | undefined
  recordUndoPoint: () => void
  requestMainFocus: () => void
  sessionId?: string | null
  sessionKey: string | null
}

/**
 * File paste and drop attachment engine. Splits drops by origin: in-app drags
 * (project tree / gutter) stay inline `@file:`/`@line:` refs the gateway
 * resolves directly; OS/Finder drops (absolute local paths a remote gateway
 * can't read, image bytes vision needs) route through the upload pipeline.
 * Off the keystroke path; consumes `insertInlineRefs` + the attach handler.
 */
export function useComposerDrop({
  cwd,
  fileGeneration,
  inputDisabled,
  insertInlineRefs,
  onAttachDroppedItems,
  queueEntryId,
  recordUndoPoint,
  requestMainFocus,
  sessionId,
  sessionKey
}: UseComposerDropArgs) {
  const [dragActive, setDragActive] = useState(false)
  const dragDepthRef = useRef(0)
  const surfaceId = useComposerSurfaceId()
  const { attachments, connectionId, profile, target } = useComposerScope()
  const { t } = useI18n()
  const portal = usePortalShell()
  const ownGeneration = useRef({ pendingPastes: 0 })
  const generation = fileGeneration ?? ownGeneration

  // File reads can span a chat, profile or queued draft change, including A → B → A.
  useLayoutEffect(() => {
    const invalidate = () => {
      generation.current = { pendingPastes: 0 }
    }
    const offRoute = $activeGatewayRoute.listen(invalidate)
    // Two gateways can serve the same profile. Ignore window and log updates on the same connection.
    const offConnection = $connection.listen((next, previous) => {
      if (connectionAuthorityKey(next) !== connectionAuthorityKey(previous)) {
        invalidate()
      }
    })

    return () => {
      offConnection()
      offRoute()
      invalidate()
    }
  }, [sessionKey, queueEntryId, connectionId, profile, generation])

  const resetDragState = () => {
    dragDepthRef.current = 0
    setDragActive(false)
  }

  // Staging inputs for OS drops, read at drop time (#52427): a local
  // connection on a shared filesystem keeps non-image OS drops as
  // original-path inline refs; remote / container / cross-filesystem
  // backends still stage. Mirrors uploadComposerAttachment's byte decision.
  const osDropStaging = (): OsDropStagingContext => ({
    backendCwd: cwd,
    remote: isSessionRemote(sessionId),
    terminalBackend: $terminalBackend.get()
  })

  const handleDragEnter = (event: ReactDragEvent<HTMLFormElement>) => {
    if (!onAttachDroppedItems || !carriesAttachments(event.dataTransfer)) {
      return
    }

    event.preventDefault()
    dragDepthRef.current += 1

    if (!dragActive) {
      setDragActive(true)
    }
  }

  const handleDragOver = (event: ReactDragEvent<HTMLFormElement>) => {
    if (!onAttachDroppedItems || !carriesAttachments(event.dataTransfer)) {
      return
    }

    event.preventDefault()
    event.dataTransfer.dropEffect = 'copy'
  }

  const handleDragLeave = (event: ReactDragEvent<HTMLFormElement>) => {
    if (!onAttachDroppedItems) {
      return
    }

    event.preventDefault()
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1)

    if (dragDepthRef.current === 0) {
      setDragActive(false)
    }
  }

  // Webapp stages on the window's route, which can already differ from this
  // chat's owner. Reject the whole batch before its first byte.
  const refusesUpload = () => {
    if (!window.hermesDesktop?.stageFileForAttach) {
      return false
    }

    const active = $connection.get()
    const uploadProfile = active?.profile?.trim() || windowProfileOverride() || 'default'
    const switchTarget =
      connectionId && connectionId !== (active?.connectionId ?? LOCAL_CONNECTION_ID)
        ? t.profiles.switchToConnection(connectionId)
        : profile && profile !== uploadProfile && t.profiles.switchToProfile(profile)

    if (switchTarget) {
      notify({ kind: 'warning', durationMs: 0, title: t.desktop.clipboardPasteFailed, message: switchTarget })
    }

    return Boolean(switchTarget)
  }

  const ingestLibrary = async (picks: readonly LibraryPick[]) => {
    const attach = onAttachDroppedItems

    if (!attach || inputDisabled) {
      return
    }

    const started = generation.current
    const isCurrent = () => started === generation.current

    const attached = await dropLibraryPicks(picks, {
      add: attachments.add,
      attachFiles: (files, current) => !refusesUpload() && attach(files, current),
      editingQueue: Boolean(queueEntryId),
      isCurrent,
      // A split names its own chat; the main composer sends to the selected one.
      target: () => draftTarget(target.startsWith('tile:') ? target.slice(5) : $selectedStoredSessionId.get())
    })

    if (attached && isCurrent()) {
      requestMainFocus()
    }
  }

  const ingestFiles = async (candidates: DroppedFile[]) => {
    const library = candidates.flatMap(candidate => candidate.library ?? [])

    if (library.length) {
      return ingestLibrary(library)
    }

    // In-app drags (project tree / gutter) are workspace-relative paths the
    // gateway resolves directly, so they stay inline @file:/@line: refs. OS
    // drops are absolute local paths a remote gateway can't read (and images
    // need byte upload for vision), so route them through the upload pipeline
    // — unless the backend resolves this machine's paths as-is (#52427).
    const attach = onAttachDroppedItems
    const { inAppRefs, osDrops } = partitionDroppedFiles(candidates, osDropStaging())
    const refs = droppedFileInlineRefs(attach ? inAppRefs : candidates, cwd)

    if (refs.length && insertInlineRefs(refs)) {
      triggerHaptic('selection')
    }

    if (attach && osDrops.length) {
      const started = generation.current
      const isCurrent = () => started === generation.current

      const attached = await attach(osDrops, isCurrent)

      if (attached && isCurrent()) {
        triggerHaptic('selection')
        requestMainFocus()
      }
    }
  }

  // An immediate Enter or a reconnect can beat the first chip. Each upload
  // belongs to the generation where its drop or paste started.
  const stageFiles = (files: DroppedFile[]) => {
    const draft = generation.current
    draft.pendingPastes++
    void ingestFiles(files).finally(() => {
      draft.pendingPastes--
    })
  }

  const handleDrop = (event: ReactDragEvent<HTMLFormElement>) => {
    if (!onAttachDroppedItems) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    resetDragState()
    stageFiles(droppedCandidates(event.dataTransfer))
  }

  const pasteFiles = (files: DroppedFile[] | null) => {
    if (!files || !onAttachDroppedItems || inputDisabled) {
      return false
    }

    if (!files.length) {
      notify({
        kind: 'warning',
        durationMs: 0,
        title: t.desktop.clipboardPasteFailed,
        message: `${t.composer.attach}: + → ${portal ? t.composer.filesAndPhotos : t.composer.files}`
      })

      return true
    }

    requestMainFocus()
    if (!files.some(file => file.library) && refusesUpload()) {
      return true
    }

    stageFiles(files)

    return true
  }

  const blockPendingPaste = () => {
    if (!generation.current.pendingPastes) {
      return false
    }

    notify({ id: 'composer-attaching', message: t.assistant.thread.attachingFile })

    return true
  }

  const pasteFromWindow = useEffectEvent(pasteFiles)
  useLayoutEffect(() => {
    if (surfaceId) {
      return onComposerFilePaste(surfaceId, pasteFromWindow)
    }
  }, [surfaceId])

  const handleInputDragOver = (event: ReactDragEvent<HTMLDivElement>) => {
    if (!carriesAttachments(event.dataTransfer)) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    event.dataTransfer.dropEffect = 'copy'
  }

  const handleInputDrop = (event: ReactDragEvent<HTMLDivElement>) => {
    if (!carriesAttachments(event.dataTransfer)) {
      // A plain text drag within the editor mutates the DOM without a
      // React-visible beforeinput (insertFromDrop), so the undo snapshot has
      // to be banked here — before Chromium applies the move.
      recordUndoPoint()

      return
    }

    const candidates = droppedCandidates(event.dataTransfer)

    if (!candidates.length) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    resetDragState()

    stageFiles(candidates)
  }

  return {
    blockPendingPaste,
    dragActive,
    handleDragEnter,
    handleDragLeave,
    handleDragOver,
    handleDrop,
    handleFilePaste: (clipboard: DataTransfer) => pasteFiles(clipboardFileDrops(clipboard)),
    handleInputDragOver,
    handleInputDrop
  }
}
