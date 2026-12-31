import type { Session } from 'electron'

import type {
  PreviewUblockController,
  PreviewUblockExtension,
  PreviewUblockSession,
  PreviewUblockState
} from './preview-ublock'
import { createPreviewUblockController } from './preview-ublock'
import {
  createPreviewUblockBlockCounter,
  type PreviewUblockBlockCounter,
  type PreviewUblockBlockCounterSession
} from './preview-ublock-block-counter'
import { createPreviewUblockInstaller, type PreviewUblockInstaller } from './preview-ublock-installer'
import {
  createPreviewUblockPopupManager,
  type PreviewUblockPopupManager,
  type PreviewUblockPopupParent,
  type PreviewUblockPopupWindow,
  type PreviewUblockPopupWindowOptions
} from './preview-ublock-popup'
import {
  createPreviewUblockRequestBlocker,
  type PreviewUblockRequestBlocker,
} from './preview-ublock-request-blocker'
import { type PreviewUblockBootstrapWindow, reconcilePreviewUblockRulesets } from './preview-ublock-rulesets'
import { createPreviewUblockSessions } from './preview-ublock-sessions'
import { readPreviewUblockSettings, writePreviewUblockSettings } from './preview-ublock-settings'
import {
  broadcastPreviewUblockStateToWindows,
  type PreviewUblockStateWindow
} from './preview-ublock-state-broadcaster'

export interface PreviewUblockOwnerWebContents {
  isDestroyed(): boolean
  send(channel: string, payload: unknown): void
}

export interface PreviewUblockRuntimeSession extends PreviewUblockSession {
  webRequest: unknown
}

export interface PreviewUblockRuntime {
  /** Filter another Preview-family session (a named profile's). Call before its first request. */
  attachSession(session: Session): void
  dispose(): Promise<void>
  getBlockedRequestCount(webContentsId: number): number
  getRequestBlockerBlockedRequestCount(): number
  getState(): PreviewUblockState
  initialize(): Promise<PreviewUblockState>
  loadRules(extensionPath: string): boolean
  /** `session` is the tab's own; the default Preview session when omitted. */
  openPopup(parent: PreviewUblockPopupParent, session?: Session): Promise<void>
  registerGuest(webContentsId: number, ownerWebContentsId: number, guest: PreviewUblockGuest): boolean
  recordBlockedRequest(webContentsId: number, requestId?: number): void
  setEnabled(enabled: boolean): Promise<PreviewUblockState>
  unregisterGuest(webContentsId: number): void
}

export interface PreviewUblockGuest {
  on(event: 'destroyed' | 'did-navigate', listener: () => void): unknown
  removeListener?(event: 'destroyed' | 'did-navigate', listener: () => void): unknown
  reload?(): unknown
}

interface PreviewUblockRuntimeDependencies {
  createInstaller?: (userDataPath: string) => Pick<PreviewUblockInstaller, 'resolve'>
  createBootstrapWindow: (session: Session) => PreviewUblockBootstrapWindow
  createPopupWindow: (options: PreviewUblockPopupWindowOptions) => PreviewUblockPopupWindow
  getPopupWorkArea?: (bounds: { height: number; width: number; x: number; y: number }) => {
    height: number
    width: number
    x: number
    y: number
  }
  getOwnerWebContents: (ownerWebContentsId: number) => PreviewUblockOwnerWebContents | null
  getStateWindows: () => readonly PreviewUblockStateWindow[]
  log: (message: string) => void
  openExternal: (url: string) => unknown
  previewSession: PreviewUblockRuntimeSession
  settingsPath: string
  userDataPath: string
}

export function createPreviewUblockRuntime({
  createBootstrapWindow,
  createPopupWindow,
  createInstaller,
  getPopupWorkArea,
  getOwnerWebContents,
  getStateWindows,
  log,
  openExternal,
  previewSession,
  settingsPath,
  userDataPath
}: PreviewUblockRuntimeDependencies): PreviewUblockRuntime {
  let controller: PreviewUblockController | null = null
  let popupManager: PreviewUblockPopupManager | null = null
  let blockCounter: PreviewUblockBlockCounter | null = null
  let requestBlocker: PreviewUblockRequestBlocker | null = null
  let unsubscribe: (() => void) | null = null
  let disposed = false
  const defaultSession = previewSession as unknown as Session

  const reconcile = (session: Session, extension: PreviewUblockExtension): Promise<boolean> =>
    reconcilePreviewUblockRulesets(() => createBootstrapWindow(session), extension.url)

  const createBlocker = (session: Session): PreviewUblockRequestBlocker =>
    createPreviewUblockRequestBlocker({
      onBlocked: details => {
        if (typeof details.webContentsId === 'number') {
          blockCounter?.recordBlockedRequest(details.webContentsId, details.id)
        }
      },
      session
    })

  const profileSessions = createPreviewUblockSessions({ createBlocker, log, reconcile })

  const requireController = (): PreviewUblockController => {
    if (!controller) {
      throw new Error('uBlock Origin Lite is not ready')
    }

    return controller
  }

  const publishState = (state: PreviewUblockState): void => {
    broadcastPreviewUblockStateToWindows(getStateWindows(), state, log)
  }

  const createController = (enabled: boolean): PreviewUblockController => {
    const installer = createInstaller?.(userDataPath) ?? createPreviewUblockInstaller({ userDataPath })

    blockCounter = createPreviewUblockBlockCounter({
      onUpdate: update => {
        const ownerWindow = getOwnerWebContents(update.ownerWebContentsId)

        if (!ownerWindow || ownerWindow.isDestroyed()) {
          return
        }

        ownerWindow.send('hermes:preview-ublock:blocked-request-count', {
          blockedRequestCount: update.blockedRequestCount,
          webContentsId: update.webContentsId
        })
      },
      session: previewSession as PreviewUblockBlockCounterSession
    })

    requestBlocker = createBlocker(defaultSession)

    const nextController = createPreviewUblockController({
      bootstrap: async (extension: PreviewUblockExtension) => {
        if (!requestBlocker?.loadRules(extension.path)) {
          return false
        }

        return reconcile(defaultSession, extension)
      },
      enabled,
      installer,
      session: previewSession
    })

    popupManager = createPreviewUblockPopupManager({
      controller: nextController,
      createWindow: createPopupWindow,
      getWorkArea: getPopupWorkArea,
      log,
      openExternal,
      session: previewSession
    })

    unsubscribe = nextController.subscribe(state => {
      const active = state.enabled && state.available && state.rulesetsReady
      requestBlocker?.setActive(active)
      const extension = active && state.extensionId ? previewSession.extensions.getExtension(state.extensionId) : null
      profileSessions.sync(extension?.path ?? null)
      blockCounter?.setActive(active)
      publishState(state)
    })

    return nextController
  }

  return {
    attachSession(session) {
      if (!disposed && session !== defaultSession) {
        profileSessions.attach(session)
      }
    },
    async dispose() {
      if (disposed) {
        return
      }

      disposed = true
      unsubscribe?.()
      unsubscribe = null
      popupManager?.dispose()
      popupManager = null
      blockCounter?.dispose()
      blockCounter = null
      requestBlocker?.dispose()
      requestBlocker = null
      profileSessions.dispose()

      if (controller) {
        await controller.dispose()
        controller = null
      }
    },
    getBlockedRequestCount(webContentsId) {
      return blockCounter?.getCount(webContentsId) ?? 0
    },
    getRequestBlockerBlockedRequestCount() {
      return requestBlocker?.getBlockedRequestCount() ?? 0
    },
    getState() {
      return requireController().getState()
    },
    async initialize() {
      if (disposed) {
        throw new Error('uBlock Origin Lite runtime is disposed')
      }

      const persistedEnabled = readPreviewUblockSettings(settingsPath).enabled

      if (!controller) {
        controller = createController(persistedEnabled)
      }

      const state = await controller.initialize()

      if (persistedEnabled && !state.enabled) {
        try {
          writePreviewUblockSettings(settingsPath, { enabled: false })
        } catch (error) {
          log(`[preview] uBlock preference reset failed: ${error instanceof Error ? error.message : String(error)}`)
        }

        log('[preview] uBlock Origin Lite cache unavailable; content blocking remains disabled')
      }

      log(
        state.available
          ? `[preview] loaded uBlock Origin Lite ${state.version ?? 'unknown'} (${state.extensionId}); rulesetsReady=${state.rulesetsReady}`
          : '[preview] uBlock Origin Lite unavailable'
      )

      return state
    },
    loadRules(extensionPath) {
      return requestBlocker?.loadRules(extensionPath) ?? false
    },
    async openPopup(parent, session = defaultSession) {
      await profileSessions.ready(session)

      if (!popupManager) {
        throw new Error('Preview uBlock popup could not be opened')
      }

      await popupManager.open(parent, session)
    },
    recordBlockedRequest(webContentsId, requestId) {
      blockCounter?.recordBlockedRequest(webContentsId, requestId)
    },
    registerGuest(webContentsId, ownerWebContentsId, guest) {
      if (!blockCounter) {
        return false
      }

      return blockCounter.registerGuest(webContentsId, ownerWebContentsId, guest)
    },
    async setEnabled(enabled) {
      const requestedEnabled = enabled === true
      const nextState = await requireController().setEnabled(requestedEnabled)

      if (!requestedEnabled || nextState.enabled) {
        try {
          writePreviewUblockSettings(settingsPath, { enabled: nextState.enabled })
        } catch (error) {
          log(`[preview] uBlock preference write failed: ${error instanceof Error ? error.message : String(error)}`)
        }
      }

      return nextState
    },
    unregisterGuest(webContentsId) {
      blockCounter?.unregisterGuest(webContentsId)
    }
  }
}
