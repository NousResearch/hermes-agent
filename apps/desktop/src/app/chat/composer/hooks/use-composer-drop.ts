import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { type DragEvent as ReactDragEvent, useEffectEvent, useLayoutEffect, useRef, useState } from 'react'

import { connectionAuthorityKey } from '@/app/session/hooks/use-prompt-actions/submission-destination'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { $activeGatewayRoute } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { $connection, $terminalBackend } from '@/store/session'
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
  const { connectionId, profile } = useComposerScope()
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
  const osDropStaging = (): OsDropStagingContext | undefined => {
    // A fresh draft has no authoritative session.info yet. The global backend
    // can still describe the previously selected profile; stage OS files until
    // the owning session exists instead of assuming its filesystem is shared.
    if (!sessionId) {
      return undefined
    }

    return {
      backendCwd: cwd,
      remote: isSessionRemote(sessionId),
      terminalBackend: $terminalBackend.get()
    }
  }

  const handleDragEnter = (event: ReactDragEvent<HTMLFormElement>) => {
    if (!onAttachDroppedItems || !dragHasAttachments(event.dataTransfer, HERMES_PATHS_MIME)) {
      return
    }

    event.preventDefault()
    dragDepthRef.current += 1

    if (!dragActive) {
      setDragActive(true)
    }
  }

  const handleDragOver = (event: ReactDragEvent<HTMLFormElement>) => {
    if (!onAttachDroppedItems || !dragHasAttachments(event.dataTransfer, HERMES_PATHS_MIME)) {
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

  const ingestFiles = async (candidates: DroppedFile[]) => {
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
    stageFiles(extractDroppedFiles(event.dataTransfer))
  }

  const pasteFiles = (files: DroppedFile[] | null) => {
    if (!files || !onAttachDroppedItems || inputDisabled) {
      return false
    }

    if (!files.length) {
      notify({
        kind: 'warning',
        title: t.desktop.clipboardPasteFailed,
        message: `${t.composer.attach}: + → ${portal ? t.composer.filesAndPhotos : t.composer.files}`
      })

      return true
    }

    requestMainFocus()
    // Webapp stages on the window's route, which can already differ from this
    // chat's owner before the paste. Reject the whole batch before its first byte.
    if (window.hermesDesktop?.stageFileForAttach) {
      const active = $connection.get()
      const uploadProfile = active?.profile?.trim() || windowProfileOverride() || 'default'
      const switchTarget = connectionId && connectionId !== (active?.connectionId ?? LOCAL_CONNECTION_ID)
        ? t.profiles.switchToConnection(connectionId)
        : profile && profile !== uploadProfile && t.profiles.switchToProfile(profile)

      if (switchTarget) {
        notify({ kind: 'warning', title: t.desktop.clipboardPasteFailed, message: switchTarget })

        return true
      }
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
    if (!dragHasAttachments(event.dataTransfer, HERMES_PATHS_MIME)) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    event.dataTransfer.dropEffect = 'copy'
  }

  const handleInputDrop = (event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasAttachments(event.dataTransfer, HERMES_PATHS_MIME)) {
      // A plain text drag within the editor mutates the DOM without a
      // React-visible beforeinput (insertFromDrop), so the undo snapshot has
      // to be banked here — before Chromium applies the move.
      recordUndoPoint()

      return
    }

    const candidates = extractDroppedFiles(event.dataTransfer)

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
