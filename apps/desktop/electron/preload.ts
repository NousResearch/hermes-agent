import { contextBridge, ipcRenderer, webFrame, webUtils } from 'electron'

import { unwrapCloudSignInIpc } from '../../shared/src/cloud-signin-ipc'

import type { AppQuestionEvent } from './app-question'
import type { DesktopDefaultProfileChange, DesktopProfileRoute } from './desktop-profile'
import type { LaunchFacts, RemoteLaunchTarget } from './feature-flags'
import type { GatewayServiceBridge, GatewayServiceStatus } from './gateway-service-types'
import type { HudModifierApi, HudModifierStatus } from './hud-modifier-types'
import type { LocalAgentBridge, LocalAgentState } from './local-agent/types'
import type { PageKeyEvent } from './preview-guest-keys'
import type { PreviewLeaveEvent } from './preview-guest-leave-question'
import type { PreviewPermissionEvent } from './preview-guest-permissions'
import type { PreviewSignInEvent } from './preview-guest-sign-in'
import type { PageIconEvent } from './preview-page-icon'
import type { LedgerCursor, OrphanTurn, PlayedSpan, SpanCommit } from './speech-ledger'
import { SPEECH_LEDGER_AVAILABLE_CHANNEL } from './speech-ledger-wiring'
import type { UserDeviceBridge } from './user-device/bridge-types'
import { customWindowControlsEnabled } from './window-controls'

/**
 * The ledger bridge is exposed ONLY when the main process registered all the
 * `hermes:speech:ledger:*` handlers (see electron/speech-ledger-wiring.ts).
 * Asked synchronously so preload's shape is atomic: there is no window in which
 * the bridge exists but the handlers do not.
 */
function speechLedgerWired(): boolean {
  try {
    return Boolean(ipcRenderer.sendSync(SPEECH_LEDGER_AVAILABLE_CHANNEL))
  } catch {
    return false
  }
}

// Which translucency the OS can back. Asked synchronously because the renderer
// needs it before its first paint, and answered by main because deciding it
// needs `os.release()` — a sandboxed preload may only require electron, events,
// timers and url, so importing node:os here throws before contextBridge runs
// and takes the ENTIRE bridge down with it (window.hermesDesktop undefined =>
// "Desktop IPC bridge is unavailable"). No reply means no glass, which degrades
// to an ordinary opaque window rather than a page thinned over nothing.
const translucencySupport = ipcRenderer.sendSync('hermes:translucency:support')
const hudWindowing = ipcRenderer.sendSync('hermes:hud:windowing')
const hudNativeDrag = hudWindowing?.nativeDrag === true

const REMOTE_KINDS = new Set<RemoteLaunchTarget['remoteKind']>(['cloud', 'ssh', 'url'])
const REMOTE_AUTH_MODES = new Set<RemoteLaunchTarget['authMode']>(['oauth', 'ssh', 'token'])
const nonEmpty = (v: unknown): v is string => typeof v === 'string' && v.length > 0

function sanitizeRemoteLaunch(value: unknown): null | RemoteLaunchTarget {
  if (!value || typeof value !== 'object') { return null }
  const r = value as Record<string, unknown>
  if (
    typeof r.baseUrl !== 'string' ||
    !nonEmpty(r.profile) ||
    !nonEmpty(r.identityFingerprint) ||
    (r.connectionId !== null && typeof r.connectionId !== 'string') ||
    !REMOTE_KINDS.has(r.remoteKind as RemoteLaunchTarget['remoteKind']) ||
    !REMOTE_AUTH_MODES.has(r.authMode as RemoteLaunchTarget['authMode'])
  ) { return null }
  return {
    authMode: r.authMode as RemoteLaunchTarget['authMode'],
    baseUrl: r.baseUrl,
    connectionId: r.connectionId as null | string,
    identityFingerprint: r.identityFingerprint,
    ...(r.isCloud === true ? { isCloud: true } : {}),
    profile: r.profile,
    ...(nonEmpty(r.remoteHost) ? { remoteHost: r.remoteHost } : {}),
    ...(nonEmpty(r.remoteProfile) ? { remoteProfile: r.remoteProfile } : {}),
    remoteKind: r.remoteKind as RemoteLaunchTarget['remoteKind'],
    ...(typeof r.sshPort === 'number' && Number.isInteger(r.sshPort) && r.sshPort > 0 ? { sshPort: r.sshPort } : {})
  }
}

const launchFlags: Partial<LaunchFacts> | undefined = ipcRenderer.sendSync('hermes:feature-flags')

// Local, sanitized skin payload for the first renderer theme paint. This does
// not wait on `gateway.ready`, so an unreachable remote primary cannot force
// the built-in palette over the skin configured on this machine.
const localSkin = ipcRenderer.sendSync('hermes:skin:local')

// This machine's UI preferences store (#145213), read before the first paint so
// a preference set in another window or in this machine's Webapp paints at once.
const uiPreferencesSnapshot = ipcRenderer.sendSync('hermes:ui-preferences:snapshot')

// Remember notifications even while the renderer is still booting with an old descriptor.
const endedLogins = new Set<string>()
const logoutListeners = new Set<(id: string) => void>()
ipcRenderer.on('hermes:remote-logout', (_event, id) => {
  endedLogins.add(id)
  logoutListeners.forEach(listener => listener(id))
})

// Main replays the cached quick-entry state on `did-finish-load`, which lands
// before the quick renderer registers `quickEntry.onState` — so that one
// delivery used to be dropped and a freshly opened window sat on "Not
// connected" until the next chat change. Buffer the latest payload from
// preload start and replay it to late subscribers. `hasQuickEntryState` is a
// separate flag because a null payload is still a state (HADESK-1348).
let quickEntryState: unknown
let hasQuickEntryState = false
const quickEntryStateListeners = new Set<(payload: unknown) => void>()
ipcRenderer.on('hermes:quick-entry:state', (_event, payload) => {
  quickEntryState = payload
  hasQuickEntryState = true

  // Snapshot + membership check: a listener that subscribes during delivery
  // already got the replay and must not be called twice, and one that
  // unsubscribes mid-fan-out must not hear this update.
  for (const listener of [...quickEntryStateListeners]) {
    if (quickEntryStateListeners.has(listener)) {
      listener(payload)
    }
  }
})

contextBridge.exposeInMainWorld('hermesDesktop', {
  onRemoteLogout: callback => {
    endedLogins.forEach(id => callback(id))
    logoutListeners.add(callback)

    return () => logoutListeners.delete(callback)
  },
  glassSupported: translucencySupport?.glass === true,
  translucencySupported: translucencySupport?.translucency === true,
  // Launch-flag fact: the app was started with --local, so the renderer may
  // show the local-models surfaces. Static for the window's lifetime.
  localModelsEnabled: launchFlags?.localModels === true,
  remoteOnlyBackend: launchFlags?.remoteOnlyBackend === true,
  // Dev-only launch fact: an unpackaged app started with --fresh-install, so
  // onboarding treats this launch as a fresh install. Always false when packaged.
  assumeFreshInstall: launchFlags?.assumeFreshInstall === true,
  // This app launch's id: the same in every window until the app quits.
  launchId: typeof launchFlags?.launchId === 'string' ? launchFlags.launchId : undefined,
  // The profile this machine serves the window's first connection as, before that connection exists.
  localProfile: typeof launchFlags?.localProfile === 'string' ? launchFlags.localProfile : null,
  remoteLaunch: sanitizeRemoteLaunch(launchFlags?.remoteLaunch),
  localSkin: localSkin && typeof localSkin === 'object' ? localSkin : null,
  uiPreferences: {
    snapshot: uiPreferencesSnapshot && typeof uiPreferencesSnapshot === 'object' ? uiPreferencesSnapshot : null,
    read: () => ipcRenderer.invoke('hermes:ui-preferences:read'),
    write: payload => ipcRenderer.invoke('hermes:ui-preferences:write', payload),
    onChanged: callback => {
      const listener = (_event, snapshot) => callback(snapshot)
      ipcRenderer.on('hermes:ui-preferences:changed', listener)

      return () => ipcRenderer.removeListener('hermes:ui-preferences:changed', listener)
    }
  },
  getConnection: (profile, opts) => ipcRenderer.invoke('hermes:connection', profile, opts).then(unwrapCloudSignInIpc),
  // Loopback origin that hosts YouTube's player for the file:// renderer.
  getEmbedHostOrigin: () => ipcRenderer.invoke('hermes:embed-host:origin'),
  // Registry-scoped backend resolution: { connectionId, profile } → descriptor.
  getConnectionFor: payload => ipcRenderer.invoke('hermes:connection:for', payload).then(unwrapCloudSignInIpc),
  getProfileRoutes: (profiles, connectionId) =>
    ipcRenderer.invoke('hermes:plugin-profile-routes', profiles, connectionId),
  relayOwnerId: () => ipcRenderer.invoke('hermes:relay-owner-id'),
  startSshGateway: (connectionId: string) => ipcRenderer.invoke('hermes:ssh-gateway:start', connectionId),
  revalidateConnection: (opts?: { connectionId?: null | string; force?: boolean; primary?: boolean }) =>
    ipcRenderer.invoke('hermes:connection:revalidate', opts),
  getGatewayWsUrl: (profile, options) =>
    ipcRenderer
      .invoke('hermes:gateway:ws-url', profile, options?.wake ? { wake: true } : undefined)
      .then(unwrapCloudSignInIpc),
  // Registry-scoped fresh WS URL: { connectionId, profile } → result shape of
  // getGatewayWsUrl, minted against that connection's backend.
  getGatewayWsUrlFor: payload => ipcRenderer.invoke('hermes:gateway:ws-url-for', payload).then(unwrapCloudSignInIpc),
  // { connectionId, profile, pluginId, path } → one-use local plugin socket URL, null, or { refused: 'permission' }.
  getPluginWsUrl: payload => ipcRenderer.invoke('hermes:plugin:ws-url', payload),
  // Union agent roster across every registered connection.
  getAgentRoster: () => ipcRenderer.invoke('hermes:agents:roster'),
  // Main → renderer: a source the last enumeration deferred can now be enumerated (a cold-start
  // Hermes Cloud listing resolved and named the machine awake), so a mounted roster re-pulls now
  // instead of waiting for a window focus. Carries no payload: nothing in the registry changed.
  onAgentRosterChanged: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:agents:roster-changed', listener)

    return () => ipcRenderer.removeListener('hermes:agents:roster-changed', listener)
  },
  openSessionWindow: (sessionId, opts) => ipcRenderer.invoke('hermes:window:openSession', sessionId, opts),
  openSessionInTerminal: (sessionId, opts) => ipcRenderer.invoke('hermes:window:openInTerminal', sessionId, opts),
  openWindow: (options?: DesktopProfileRoute) => ipcRenderer.invoke('hermes:window:openInstance', options),
  openBrowserWindow: tabId => ipcRenderer.invoke('hermes:window:openBrowser', tabId),
  windowRelay: {
    send: payload => ipcRenderer.send('hermes:window:relay', payload),
    onMessage: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:window:relay', listener)

      return () => ipcRenderer.removeListener('hermes:window:relay', listener)
    }
  },
  onBrowserPopoutClosed: callback => {
    const listener = (_event, tabId) => callback(tabId)
    ipcRenderer.on('hermes:browser-popout:closed', listener)

    return () => ipcRenderer.removeListener('hermes:browser-popout:closed', listener)
  },
  claimAmbientCue: key => ipcRenderer.invoke('hermes:ambient:claim', key),
  // Read-aloud delivery core: the persisted SpeechLedger lives in the MAIN process
  // (single writer). The renderer asks it what has actually PLAYED and commits only
  // on an observed end. Exposed only when main registered its handlers, so the
  // renderer's in-memory fallback is a decision, not a swallowed rejection.
  ...(speechLedgerWired()
    ? {
        speechLedger: {
          cursor: (turnId: string): Promise<LedgerCursor> => ipcRenderer.invoke('hermes:speech:ledger:cursor', turnId),
          commit: (entry: SpanCommit): Promise<{ ok: boolean }> =>
            ipcRenderer.invoke('hermes:speech:ledger:commit', entry),
          bind: (request: { pendingTurnId: string; turnId: string }): Promise<{ ok: boolean }> =>
            ipcRenderer.invoke('hermes:speech:ledger:bind', request),
          claim: (request: { turnId: string; windowId: string }): Promise<boolean> =>
            ipcRenderer.invoke('hermes:speech:ledger:claim', request),
          release: (request: { turnId: string; windowId: string }): Promise<{ ok: boolean }> =>
            ipcRenderer.invoke('hermes:speech:ledger:release', request),
          halt: (turnId: string): Promise<{ ok: boolean }> => ipcRenderer.invoke('hermes:speech:ledger:halt', turnId),
          orphans: (withinMs: number): Promise<OrphanTurn[]> =>
            ipcRenderer.invoke('hermes:speech:ledger:orphans', withinMs),
          played: (withinMs: number): Promise<PlayedSpan[]> => ipcRenderer.invoke('hermes:speech:ledger:played', withinMs)
        }
      }
    : {}),
  windowControls: {
    custom: customWindowControlsEnabled(),
    minimize: () => ipcRenderer.send('hermes:window-control', 'minimize'),
    toggleMaximize: () => ipcRenderer.send('hermes:window-control', 'toggle-maximize'),
    close: () => ipcRenderer.send('hermes:window-control', 'close')
  },
  wakeIndicator: {
    getState: () => ipcRenderer.invoke('hermes:wake-indicator:get'),
    setState: state => ipcRenderer.send('hermes:wake-indicator:set', state),
    onState: callback => {
      const listener = (_event, state) => callback(state)
      ipcRenderer.on('hermes:wake-indicator:state', listener)

      return () => ipcRenderer.removeListener('hermes:wake-indicator:state', listener)
    }
  },
  chatOnboarding: {
    size: mode => ipcRenderer.send('hermes:window:size', mode)
  },
  petOverlay: {
    // Main renderer → main process: window lifecycle + drag. `request` is
    // `{ bounds, screen }`; resolves with the screen bounds it actually used.
    open: request => ipcRenderer.invoke('hermes:pet-overlay:open', request),
    close: () => ipcRenderer.invoke('hermes:pet-overlay:close'),
    setBounds: bounds => ipcRenderer.send('hermes:pet-overlay:set-bounds', bounds),
    setIgnoreMouse: ignore => ipcRenderer.send('hermes:pet-overlay:ignore-mouse', ignore),
    // Flip the overlay focusable (and focus it) while the composer needs keys.
    setFocusable: focusable => ipcRenderer.send('hermes:pet-overlay:set-focusable', focusable),
    // Main renderer → overlay (forwarded by main): push the latest pet state.
    pushState: payload => ipcRenderer.send('hermes:pet-overlay:state', payload),
    // Overlay → main renderer (forwarded by main): pop back in / composer submit.
    control: payload => ipcRenderer.send('hermes:pet-overlay:control', payload),
    // Overlay subscribes to state pushes.
    onState: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:pet-overlay:state', listener)

      return () => ipcRenderer.removeListener('hermes:pet-overlay:state', listener)
    },
    // Main renderer subscribes to overlay control messages.
    onControl: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:pet-overlay:control', listener)

      return () => ipcRenderer.removeListener('hermes:pet-overlay:control', listener)
    }
  },
  // HUD mode: the chrome-free floating chat. A full app renderer (own gateway)
  // sized as a floating bar, so it mounts the real composer. Main owns the
  // window; `onChanged` keeps every window's toggle truthful.
  hud: {
    nativeDrag: hudNativeDrag,
    windowing: {
      clientPlacement: hudWindowing?.clientPlacement !== false,
      controlDrag: hudWindowing?.controlDrag === true,
      nativeDrag: hudNativeDrag,
      solid: hudWindowing?.solid === true,
      workspaceTransfer: hudWindowing?.workspaceTransfer === true
    },
    open: request => ipcRenderer.invoke('hermes:hud:open', request),
    close: () => ipcRenderer.invoke('hermes:hud:close'),
    setIgnoreMouse: ignore => ipcRenderer.send('hermes:hud:ignore-mouse', ignore),
    beginMove: () => ipcRenderer.send('hermes:hud:begin-move'),
    endMove: () => ipcRenderer.send('hermes:hud:end-move'),
    moveBy: delta => ipcRenderer.send('hermes:hud:move-by', delta),
    setWorkspaceTransfer: transferring => ipcRenderer.send('hermes:hud:workspace-transfer', transferring),
    setBounds: bounds => ipcRenderer.send('hermes:hud:set-bounds', bounds),
    resetLayout: () => ipcRenderer.invoke('hermes:hud:reset-layout'),
    // Whether the band covers the window below the bar. Main pairs it with the
    // user's translucency setting to decide the native frost (macOS vibrancy /
    // Windows 11 DWM backdrop) — see hudFrostFor.
    setFrost: showing => ipcRenderer.invoke('hermes:hud:frost', showing),
    // The HUD tells main which session it is on; main hands that back to the
    // app window when the HUD closes, so the app can re-home onto it.
    setSession: sessionId => ipcRenderer.send('hermes:hud:session', sessionId),
    onGoto: callback => {
      const listener = (_event, sessionId) => callback(sessionId)
      ipcRenderer.on('hermes:hud:goto', listener)

      return () => ipcRenderer.removeListener('hermes:hud:goto', listener)
    },
    onChanged: callback => {
      const listener = (_event, state) => callback(state)
      ipcRenderer.on('hermes:hud:changed', listener)

      return () => ipcRenderer.removeListener('hermes:hud:changed', listener)
    },
    // Linux only, and silent elsewhere: where the cursor is, in page
    // coordinates, or null when it has left the window. Stands in for the
    // mousemove that `setIgnoreMouseEvents(true, { forward: true })` delivers on
    // macOS and Windows but not here.
    onCursor: callback => {
      const listener = (_event, point) => callback(point)
      ipcRenderer.on('hermes:hud:cursor', listener)

      return () => ipcRenderer.removeListener('hermes:hud:cursor', listener)
    },
    // Main's game-overlay watch: whether a fullscreen app (a game) is under
    // the HUD, so the renderer can step back to the low-opacity overlay
    // treatment while one owns the screen.
    onGameOverlay: callback => {
      const listener = (_event, state) => callback(state)
      ipcRenderer.on('hermes:hud:game-overlay', listener)

      return () => ipcRenderer.removeListener('hermes:hud:game-overlay', listener)
    }
  },
  hudModifier: {
    getSettings: () => ipcRenderer.invoke('hermes:hud-modifier:settings:get'),
    setEnabled: enabled => ipcRenderer.invoke('hermes:hud-modifier:settings:set', enabled),
    openPermissionSettings: () => ipcRenderer.invoke('hermes:hud-modifier:permission'),
    onStatus: callback => {
      const listener = (_event: Electron.IpcRendererEvent, status: HudModifierStatus) => callback(status)
      ipcRenderer.on('hermes:hud-modifier:status', listener)

      return () => ipcRenderer.removeListener('hermes:hud-modifier:status', listener)
    }
  } satisfies HudModifierApi,
  // macOS native screenshot gesture; captures require a main-issued request.
  screenshot:
    process.platform === 'darwin'
      ? {
          getSettings: () => ipcRenderer.invoke('hermes:screenshot:settings:get'),
          setEnabled: enabled => ipcRenderer.invoke('hermes:screenshot:settings:set', enabled),
          openPermissionSettings: kind => ipcRenderer.invoke('hermes:screenshot:permission', kind),
          capture: requestId => ipcRenderer.invoke('hermes:screenshot:capture', requestId),
          onStatus: callback => {
            const listener = (_event, status) => callback(status)
            ipcRenderer.on('hermes:screenshot:status', listener)

            return () => ipcRenderer.removeListener('hermes:screenshot:status', listener)
          },
          onRequest: callback => {
            const channel = 'hermes:screenshot:request'
            const listener = (_event, requestId) => callback(requestId)

            if (ipcRenderer.listenerCount(channel) === 0) {
              ipcRenderer.send('hermes:screenshot:subscribe', true)
            }

            ipcRenderer.on(channel, listener)

            return () => {
              ipcRenderer.removeListener(channel, listener)

              if (ipcRenderer.listenerCount(channel) === 0) {
                ipcRenderer.send('hermes:screenshot:subscribe', false)
              }
            }
          }
        }
      : undefined,
  // Quick Entry: the global-hotkey mini composer window. Main owns the OS
  // shortcut + the persisted preference; the quick window only captures text
  // and hands it back, and the primary renderer submits it through the normal
  // prompt path.
  quickEntry: {
    getSettings: () => ipcRenderer.invoke('hermes:quick-entry:settings:get'),
    setSettings: patch => ipcRenderer.invoke('hermes:quick-entry:settings:set', patch),
    // Invoke returns the delivery result so the draft is not lost (#85590).
    submit: payload => ipcRenderer.invoke('hermes:quick-entry:submit', payload),
    // Main cannot invoke the primary renderer, so it receives this ack (#85590).
    ackSubmit: (correlationId, result) => ipcRenderer.send('hermes:quick-entry:ack', { correlationId, result }),
    dismiss: () => ipcRenderer.send('hermes:quick-entry:dismiss'),
    // Quick window only: other apps' windows by name, capture of the one picked,
    // and dropping a captured image the user removed before sending.
    listWindows: () => ipcRenderer.invoke('hermes:quick-entry:windows'),
    captureWindow: choiceId => ipcRenderer.invoke('hermes:quick-entry:capture-window', choiceId),
    releaseWindow: attachmentId => ipcRenderer.invoke('hermes:quick-entry:release-window', attachmentId),
    // Primary renderer → main → quick window: gateway connection state + the
    // recent-session options the target picker offers. Main caches the latest
    // payload so a freshly spawned quick window starts from truth.
    pushState: payload => ipcRenderer.send('hermes:quick-entry:state', payload),
    // Quick window subscribes to those pushes. A push that already arrived
    // (main's did-finish-load replay) is delivered synchronously here.
    onState: callback => {
      quickEntryStateListeners.add(callback)

      if (hasQuickEntryState) {
        callback(quickEntryState)
      }

      return () => quickEntryStateListeners.delete(callback)
    },
    // Main → primary renderer: a submit captured by the quick window.
    onSubmit: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:quick-entry:submit', listener)

      return () => ipcRenderer.removeListener('hermes:quick-entry:submit', listener)
    },
    // Main → quick window: you were just summoned (reset draft + refocus).
    onShown: callback => {
      const listener = () => callback()
      ipcRenderer.on('hermes:quick-entry:shown', listener)

      return () => ipcRenderer.removeListener('hermes:quick-entry:shown', listener)
    },
    // Main → quick window: the outcome of a submit whose relay already timed
    // out. Delivery is now KNOWN — reconcile the unknown state instead of
    // leaving the user to resend a prompt that may already be delivered.
    onLateResult: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:quick-entry:late-result', listener)

      return () => ipcRenderer.removeListener('hermes:quick-entry:late-result', listener)
    }
  },
  getBootProgress: () => ipcRenderer.invoke('hermes:boot-progress:get'),
  getConnectionConfig: profile => ipcRenderer.invoke('hermes:connection-config:get', profile),
  transferSource: profile => ipcRenderer.invoke('hermes:transfer-source', profile),
  saveConnectionConfig: payload => ipcRenderer.invoke('hermes:connection-config:save', payload),
  applyConnectionConfig: payload => ipcRenderer.invoke('hermes:connection-config:apply', payload),
  testConnectionConfig: payload => ipcRenderer.invoke('hermes:connection-config:test', payload),
  // Plugin SDK host.setProfileBackend / clearProfileBackend: main confirms
  // natively before a plugin's backend serves, or stops serving, a profile.
  setProfileBackend: payload => ipcRenderer.invoke('hermes:profile-backend:set', payload),
  confirmSetProfileBackend: payload => ipcRenderer.invoke('hermes:profile-backend:confirm-set', payload),
  clearProfileBackend: payload => ipcRenderer.invoke('hermes:profile-backend:clear', payload),
  confirmClearProfileBackend: payload => ipcRenderer.invoke('hermes:profile-backend:confirm-clear', payload),
  // Opt-in OS-keychain encryption for stored gateway secrets (default off —
  // see secret-storage-policy.ts). get never touches the OS keychain.
  getSecretStorageEncryption: () => ipcRenderer.invoke('hermes:secret-storage:get'),
  setSecretStorageEncryption: (on: boolean) => ipcRenderer.invoke('hermes:secret-storage:set', on),
  // v2 multi-connection registry: named agent sources (local / remote / cloud / ssh).
  connections: {
    list: () => ipcRenderer.invoke('hermes:connections:list'),
    updateBlockers: () => ipcRenderer.invoke('hermes:connections:update-blockers'),
    save: payload => ipcRenderer.invoke('hermes:connections:save', payload),
    remove: id => ipcRenderer.invoke('hermes:connections:remove', id),
    setPrimary: id => ipcRenderer.invoke('hermes:connections:set-primary', id),
    setLaunchMode: mode => ipcRenderer.invoke('hermes:connections:set-launch-mode', mode),
    setLastUsed: id => ipcRenderer.invoke('hermes:connections:set-last-used', id),
    test: id => ipcRenderer.invoke('hermes:connections:test', id),
    updateManaged: id => ipcRenderer.invoke('hermes:connections:update-managed', id),
    // Fan out `hermes update` to every eligible registered connection.
    // Optional excludeIds skips rows the caller updates through another path.
    updateAll: options => ipcRenderer.invoke('hermes:connections:update-all', options),
    // Registry lifecycle push (main → renderer): a connection was removed or
    // materially edited, so secondaries scoped to it must be disposed (and,
    // for edits, re-dialed at the new target).
    onChanged: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:connections:changed', listener)

      return () => ipcRenderer.removeListener('hermes:connections:changed', listener)
    },
    adoptSignIn: id => ipcRenderer.invoke('hermes:connections:adopt-sign-in', id)
  },
  sshConfigHosts: () => ipcRenderer.invoke('hermes:ssh-config:hosts'),
  sshResolveHost: host => ipcRenderer.invoke('hermes:ssh-config:resolve', host),
  probeConnectionConfig: remoteUrl => ipcRenderer.invoke('hermes:connection-config:probe', remoteUrl),
  // `options` lets a registry-editor draft sign in BEFORE it is saved: the
  // main process settles the draft's connection id up front so the login
  // window writes into the per-connection cookie jar the saved entry will
  // read (not the legacy shared jar an unsaved URL would fall back to).
  oauthLoginConnectionConfig: (remoteUrl, options) =>
    ipcRenderer.invoke('hermes:connection-config:oauth-login', remoteUrl, options),
  oauthLogoutConnectionConfig: remoteUrl => ipcRenderer.invoke('hermes:connection-config:oauth-logout', remoteUrl),
  // Hermes Cloud: one system-browser sign-in powers discovery + silent
  // per-agent sign-in (portal token exchange).
  cloud: {
    status: () => ipcRenderer.invoke('hermes:cloud:status'),
    login: () => ipcRenderer.invoke('hermes:cloud:login'),
    cancelLogin: () => ipcRenderer.invoke('hermes:cloud:login-cancel'),
    loginUrl: () => ipcRenderer.invoke('hermes:cloud:login-url'),
    logout: () => ipcRenderer.invoke('hermes:cloud:logout'),
    discover: () => ipcRenderer.invoke('hermes:cloud:discover'),
    agentSignIn: (dashboardUrl, agentId) => ipcRenderer.invoke('hermes:cloud:agent-sign-in', dashboardUrl, agentId)
  },
  profile: {
    getDefault: () => ipcRenderer.invoke('hermes:profile:default:get'),
    setDefault: (route: DesktopProfileRoute) => ipcRenderer.invoke('hermes:profile:default:set', route),
    onDefaultChanged: (callback: (route: DesktopProfileRoute | null, change?: DesktopDefaultProfileChange) => void) => {
      const listener = (
        _event: Electron.IpcRendererEvent,
        route: DesktopProfileRoute | null,
        change?: DesktopDefaultProfileChange
      ) => callback(route, change)
      ipcRenderer.on('hermes:profile:default:changed', listener)

      return () => ipcRenderer.removeListener('hermes:profile:default:changed', listener)
    },
    downloadArchive: (profile, options) =>
      ipcRenderer.invoke('hermes:profile:downloadArchive', { ...options, profile }).then(unwrapCloudSignInIpc),
    get: () => ipcRenderer.invoke('hermes:profile:get'),
    remember: name => ipcRenderer.invoke('hermes:profile:remember', name),
    importConnections: (record: Record<string, string>) =>
      ipcRenderer.invoke('hermes:profile:connections:import', record),
    rememberConnection: (connectionId: string, profile: string) =>
      ipcRenderer.invoke('hermes:profile:connections:remember', connectionId, profile),
    set: name => ipcRenderer.invoke('hermes:profile:set', name)
  },
  // Main answers with its envelope (apps/shared/src/cloud-signin-ipc.ts): the
  // remote body, a refused Cloud sign-in, or an expected 404 (which Electron
  // would otherwise log with a stack), each its own variant, never by shape.
  api: request => ipcRenderer.invoke('hermes:api', request).then(unwrapCloudSignInIpc),
  notify: payload => ipcRenderer.invoke('hermes:notify', payload),
  notifySeen: sessionId => ipcRenderer.invoke('hermes:notify:seen', sessionId),
  notifySupported: () => ipcRenderer.invoke('hermes:notify:supported'),
  doNotDisturb: process.platform === 'linux' ? () => ipcRenderer.invoke('hermes:do-not-disturb') : undefined,
  claimStartupLatency: () => ipcRenderer.invoke('hermes:startup-latency:claim'),
  gatewayConnected: () => ipcRenderer.send('hermes:gateway:connected'),
  requestMicrophoneAccess: () => ipcRenderer.invoke('hermes:requestMicrophoneAccess'),
  readWindowBelow: () => ipcRenderer.invoke('hermes:window:readBelow'),
  readFileDataUrl: (filePath, mode) => ipcRenderer.invoke('hermes:readFileDataUrl', filePath, mode),
  readFileDataUrlForAttach: filePath => ipcRenderer.invoke('hermes:readFileDataUrlForAttach', filePath),
  uploadLocalFile: request => ipcRenderer.invoke('hermes:uploadLocalFile', request).then(unwrapCloudSignInIpc),
  dataUrlReadMax: {
    get: () => ipcRenderer.invoke('hermes:data-url-read-max:get'),
    set: maxMb => ipcRenderer.invoke('hermes:data-url-read-max:set', maxMb)
  },
  readFileText: (filePath, options) => ipcRenderer.invoke('hermes:readFileText', filePath, options),
  readPluginSource: (filePath: string) => ipcRenderer.invoke('hermes:readPluginSource', filePath),
  selectPaths: options => ipcRenderer.invoke('hermes:selectPaths', options),
  selectSavePath: options => ipcRenderer.invoke('hermes:selectSavePath', options),
  saveTextFileAs: request => ipcRenderer.invoke('hermes:saveTextFileAs', request),
  writeClipboard: text => ipcRenderer.invoke('hermes:writeClipboard', text),
  readClipboard: () => ipcRenderer.invoke('hermes:readClipboard'),
  saveGatewayFile: payload => ipcRenderer.invoke('hermes:saveGatewayFile', payload),
  saveImageFromUrl: url => ipcRenderer.invoke('hermes:saveImageFromUrl', url),
  contextMenuEdit: command => ipcRenderer.invoke('hermes:context-menu:edit', command),
  contextMenuCopyImage: () => ipcRenderer.invoke('hermes:context-menu:copy-image'),
  contextMenuSpellcheck: action => ipcRenderer.invoke('hermes:context-menu:spellcheck', action),
  contextMenuGuestAddWord: payload => ipcRenderer.invoke('hermes:context-menu:guest-add-word', payload),
  spellcheckDictionary: (op, word) => ipcRenderer.invoke('hermes:spellcheck:dictionary', { op, word }),
  onContextMenuSpellcheck: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:context-menu-spellcheck', listener)

    return () => ipcRenderer.removeListener('hermes:context-menu-spellcheck', listener)
  },
  saveImageBuffer: (data, ext, name) => ipcRenderer.invoke('hermes:saveImageBuffer', { data, ext, name }),
  capturePreview: payload => ipcRenderer.invoke('hermes:capturePreview', payload),
  savePastedText: text => ipcRenderer.invoke('hermes:savePastedText', { text }),
  saveClipboardImage: () => ipcRenderer.invoke('hermes:saveClipboardImage'),
  clipboardHoldsPathlessFile: () => ipcRenderer.invoke('hermes:clipboardHoldsPathlessFile'),
  getPathForFile: file => {
    try {
      return webUtils.getPathForFile(file) || ''
    } catch {
      return ''
    }
  },
  normalizePreviewTarget: (target, baseDir, mode) =>
    ipcRenderer.invoke('hermes:normalizePreviewTarget', target, baseDir, mode),
  watchPreviewFile: url => ipcRenderer.invoke('hermes:watchPreviewFile', url),
  watchDirectory: dir => ipcRenderer.invoke('hermes:watchDirectory', dir),
  stopPreviewFileWatch: id => ipcRenderer.invoke('hermes:stopPreviewFileWatch', id),
  setActiveWork: payload => ipcRenderer.send('hermes:active-work', payload),
  onAppQuestion: callback => {
    const listener = (_event: Electron.IpcRendererEvent, question: AppQuestionEvent) => callback(question)
    ipcRenderer.on('hermes:app-question', listener)

    return () => ipcRenderer.removeListener('hermes:app-question', listener)
  },
  replyToAppQuestion: (id, reply) => ipcRenderer.send('hermes:app-question:reply', id, reply),
  scheduleStreamWorkWake: (token, delayMs) => ipcRenderer.send('hermes:stream-work-wake', { token, delayMs }),
  onStreamWorkWake: callback => {
    const listener = (_event, token) => callback(token)
    ipcRenderer.on('hermes:stream-work-ready', listener)

    return () => ipcRenderer.removeListener('hermes:stream-work-ready', listener)
  },
  setTitleBarTheme: payload => ipcRenderer.send('hermes:titlebar-theme', payload),
  setNativeTheme: mode => ipcRenderer.send('hermes:native-theme', mode),
  setTranslucency: payload => ipcRenderer.send('hermes:translucency', payload),
  setKeepAwake: mode => ipcRenderer.send('hermes:keep-awake', mode),
  // Once per computer, after a timed sleep interrupted a turn with keep-awake off.
  onKeepAwakeOffer: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:keep-awake-offer', listener)

    return () => ipcRenderer.removeListener('hermes:keep-awake-offer', listener)
  },
  minimizeToTray: {
    get: () => ipcRenderer.invoke('hermes:minimize-to-tray:get'),
    set: on => ipcRenderer.invoke('hermes:minimize-to-tray:set', on),
    onChanged: callback => {
      const listener = (_event, status) => callback(status)
      ipcRenderer.on('hermes:minimize-to-tray:changed', listener)

      return () => ipcRenderer.removeListener('hermes:minimize-to-tray:changed', listener)
    }
  },
  gatewayService: {
    get: () => ipcRenderer.invoke('hermes:gateway-service:get'),
    set: enabled => ipcRenderer.invoke('hermes:gateway-service:set', enabled),
    onChanged: callback => {
      const listener = (_event: unknown, status: GatewayServiceStatus) => callback(status)
      ipcRenderer.on('hermes:gateway-service:changed', listener)

      return () => ipcRenderer.removeListener('hermes:gateway-service:changed', listener)
    }
  } satisfies GatewayServiceBridge,
  ...(launchFlags?.localAgent === true
    ? {
        localAgent: {
          act: action => ipcRenderer.invoke('hermes:local-agent:act', action),
          onChanged: callback => {
            const listener = (_event: unknown, state: LocalAgentState) => callback(state)
            ipcRenderer.on('hermes:local-agent:changed', listener)

            return () => ipcRenderer.removeListener('hermes:local-agent:changed', listener)
          },
          autostart: () => ipcRenderer.invoke('hermes:local-agent:autostart'),
          setAutostart: enabled => ipcRenderer.invoke('hermes:local-agent:set-autostart', enabled === true)
        } satisfies LocalAgentBridge
      }
    : {}),
  setDisableF12: blocked => ipcRenderer.send('hermes:devtools:disable-f12', blocked),
  setF12ShortcutActive: active => ipcRenderer.send('hermes:f12ShortcutActive', Boolean(active)),
  setF11ShortcutActive: active => ipcRenderer.send('hermes:f11ShortcutActive', Boolean(active)),
  onF12Shortcut: (callback) => {
    const listener = (_event, input) => callback(input)
    ipcRenderer.on('hermes:f12-shortcut', listener)

    return () => ipcRenderer.removeListener('hermes:f12-shortcut', listener)
  },
  onF11Shortcut: callback => {
    const listener = (_event, input) => callback(input)
    ipcRenderer.on('hermes:f11-shortcut', listener)

    return () => ipcRenderer.removeListener('hermes:f11-shortcut', listener)
  },
  setArchiveUndoShortcutActive: active => ipcRenderer.send('hermes:archiveUndoShortcutActive', Boolean(active)),
  onUndoShortcut: callback => {
    const listener = (_event: Electron.IpcRendererEvent, source?: 'menu') => callback(source)
    ipcRenderer.on('hermes:undo-shortcut', listener)

    return () => ipcRenderer.removeListener('hermes:undo-shortcut', listener)
  },
  setPreviewSelectAllActive: active => ipcRenderer.send('hermes:previewSelectAllActive', Boolean(active)),
  onPreviewSelectAll: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:preview-select-all', listener)

    return () => ipcRenderer.removeListener('hermes:preview-select-all', listener)
  },
  setPreviewShortcutActive: active => ipcRenderer.send('hermes:previewShortcutActive', Boolean(active)),
  setPreviewGuestMachine: (webContentsId, machine, tabId) =>
    ipcRenderer.send('hermes:preview-guest-machine', webContentsId, machine, tabId),
  setPreviewGuestHidden: (webContentsId, hidden) =>
    ipcRenderer.send('hermes:preview-guest-hidden', { webContentsId, hidden: Boolean(hidden) }),
  beginPreviewGuestActivity: webContentsId => ipcRenderer.invoke('hermes:preview-guest-activity:begin', webContentsId),
  endPreviewGuestActivity: token => ipcRenderer.invoke('hermes:preview-guest-activity:end', token),
  executePreviewGuestScript: (token, code) => ipcRenderer.invoke('hermes:preview-guest-activity:script', token, code),
  onPreviewSignIn: callback => {
    const listener = (_event: Electron.IpcRendererEvent, payload: PreviewSignInEvent) => callback(payload)
    ipcRenderer.on('hermes:preview-sign-in', listener)

    return () => ipcRenderer.removeListener('hermes:preview-sign-in', listener)
  },
  answerPreviewSignIn: (webContentsId, id, reply) =>
    ipcRenderer.invoke('hermes:preview-sign-in:answer', webContentsId, id, reply),
  onPreviewLeave: callback => {
    const listener = (_event: Electron.IpcRendererEvent, payload: PreviewLeaveEvent) => callback(payload)
    ipcRenderer.on('hermes:preview-leave', listener)

    return () => ipcRenderer.removeListener('hermes:preview-leave', listener)
  },
  startPreviewPrint: (webContentsId, by) => ipcRenderer.invoke('hermes:preview-print:start', webContentsId, by),
  notePreviewPrint: (webContentsId, notice) => ipcRenderer.send('hermes:preview-print', webContentsId, notice),
  onPreviewPageKey: callback => {
    const listener = (_event: Electron.IpcRendererEvent, payload: PageKeyEvent) => callback(payload)
    ipcRenderer.on('hermes:preview-page-key', listener)

    return () => ipcRenderer.removeListener('hermes:preview-page-key', listener)
  },
  onPreviewPageIcon: callback => {
    const listener = (_event: Electron.IpcRendererEvent, payload: PageIconEvent) => callback(payload)
    ipcRenderer.on('hermes:preview-page-icon', listener)

    return () => ipcRenderer.removeListener('hermes:preview-page-icon', listener)
  },
  announcePreviewNavigation: (webContentsId, notice) =>
    ipcRenderer.send('hermes:preview-leave:navigation', webContentsId, notice),
  repeatPreviewStep: (webContentsId, question) =>
    ipcRenderer.invoke('hermes:preview-leave:step', webContentsId, question),
  previewPagesUnsaved: (webContentsIds, poppedTabIds) =>
    ipcRenderer.invoke('hermes:preview-leave:unsaved', webContentsIds, poppedTabIds),
  onPreviewPermission: callback => {
    const listener = (_event: Electron.IpcRendererEvent, payload: PreviewPermissionEvent) => callback(payload)
    ipcRenderer.on('hermes:preview-permission', listener)

    return () => ipcRenderer.removeListener('hermes:preview-permission', listener)
  },
  answerPreviewPermission: (webContentsId, id, allow) =>
    ipcRenderer.invoke('hermes:preview-permission:answer', webContentsId, id, allow),
  stopPreviewCapture: webContentsId => ipcRenderer.invoke('hermes:preview-permission:stop', webContentsId),
  acceptPreviewCertificate: webContentsId => ipcRenderer.invoke('hermes:preview-certificate:accept', webContentsId),
  readPreviewGuestFrame: (webContentsId, steps, code) =>
    ipcRenderer.invoke('hermes:preview-guest-frame:read', webContentsId, steps, code),
  syncPreviewSignins: request => ipcRenderer.invoke('hermes:preview-signins:sync', request),
  migratePreviewSigninsForProfile: (request: { oldProfile: string; newProfile: string }) =>
    ipcRenderer.invoke('hermes:preview-signins:profile-renamed', request),
  dropPreviewSigninsForProfile: (request: { profile: string }) =>
    ipcRenderer.invoke('hermes:preview-signins:profile-deleted', request),
  openExternal: url => ipcRenderer.invoke('hermes:openExternal', url),
  freeTierChallenge: {
    // Load the account service's challenge page in a hidden window (revealed
    // only if the page asks for the human). Resolves with how it ended.
    run: request => ipcRenderer.invoke('hermes:freeTierChallenge:run', request)
  },
  mcpOauth: {
    // One-shot loopback listener for MCP OAuth against remote backends: bind
    // on this machine, hand redirectUri to mcp.servers.oauth.start, then wait
    // for the provider redirect and relay code/state via oauth.callback.
    listen: () => ipcRenderer.invoke('hermes:mcp-oauth:listen'),
    wait: (id, timeoutMs) => ipcRenderer.invoke('hermes:mcp-oauth:wait', id, timeoutMs),
    cancel: id => ipcRenderer.invoke('hermes:mcp-oauth:cancel', id)
  },
  openPreviewInBrowser: url => ipcRenderer.invoke('hermes:openPreviewInBrowser', url),
  reachPreviewUrl: (url, owner) => ipcRenderer.invoke('hermes:preview:reach', url, owner),
  getConnectionTarget: profile => ipcRenderer.invoke('hermes:connection:target', profile),
  setActiveConnectionRoute: route => ipcRenderer.send('hermes:connection:active-route', route),
  fetchLinkTitle: url => ipcRenderer.invoke('hermes:fetchLinkTitle', url),
  resolveFavicon: url => ipcRenderer.invoke('hermes:resolveFavicon', url),
  sanitizeWorkspaceCwd: cwd => ipcRenderer.invoke('hermes:workspace:sanitize', cwd),
  settings: {
    getDefaultProjectDir: () => ipcRenderer.invoke('hermes:setting:defaultProjectDir:get'),
    setDefaultProjectDir: dir => ipcRenderer.invoke('hermes:setting:defaultProjectDir:set', dir),
    pickDefaultProjectDir: () => ipcRenderer.invoke('hermes:setting:defaultProjectDir:pick')
  },
  preparedSubmissions: {
    read: () => ipcRenderer.invoke('hermes:prepared-submissions:read'),
    update: (key, entry) => ipcRenderer.invoke('hermes:prepared-submissions:update', key, entry),
    compareAndSet: (key, expected, entry) =>
      ipcRenderer.invoke('hermes:prepared-submissions:compare-and-set', key, expected, entry)
  },
  zoom: {
    // Current zoom of this window, as { level, percent }.
    get: () => ipcRenderer.invoke('hermes:zoom:get'),
    // Synchronous zoom factor (1 = 100%). Coordinate math needs it in the
    // same tick as the event it converts, so no IPC round-trip here.
    factor: () => webFrame.getZoomFactor(),
    setPercent: percent => ipcRenderer.send('hermes:zoom:set-percent', percent),
    // Fires on every zoom change, including the Ctrl/Cmd +/-/0 shortcuts,
    // so the settings UI can stay in sync with the keyboard.
    onChanged: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:zoom:changed', listener)

      return () => ipcRenderer.removeListener('hermes:zoom:changed', listener)
    }
  },
  // Zoom of one Browser page, separate from the window zoom above.
  pageZoom: {
    get: webContentsId => ipcRenderer.invoke('hermes:page-zoom:get', webContentsId),
    change: (webContentsId, action) => ipcRenderer.send('hermes:page-zoom:change', webContentsId, action),
    onChanged: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:page-zoom:changed', listener)

      return () => ipcRenderer.removeListener('hermes:page-zoom:changed', listener)
    }
  },
  revealLogs: () => ipcRenderer.invoke('hermes:logs:reveal'),
  takeCrashRecoveryNotices: () => ipcRenderer.invoke('hermes:crash-notice:take'),
  getRecentLogs: () => ipcRenderer.invoke('hermes:logs:recent'),
  // Fire-and-forget: persists a renderer error-boundary catch (with component
  // stack) to desktop.log so crashes survive the window (#79428).
  reportRendererError: report => ipcRenderer.send('hermes:logs:renderer-error', report),
  logLine: (line: string): void => ipcRenderer.send('hermes:logs:renderer-line', line),
  readDir: dirPath => ipcRenderer.invoke('hermes:fs:readDir', dirPath),
  gitRoot: startPath => ipcRenderer.invoke('hermes:fs:gitRoot', startPath),
  revealPath: targetPath => ipcRenderer.invoke('hermes:fs:reveal', targetPath),
  openDir: dirPath => ipcRenderer.invoke('hermes:fs:openDir', dirPath),
  desktopPluginsRoot: () => ipcRenderer.invoke('hermes:fs:desktopPluginsRoot'),
  reconcileDesktopPlugins: async () => (await ipcRenderer.invoke('hermes:fs:reconcileDesktopPlugins')).published,
  reconcileDesktopPluginsReport: () => ipcRenderer.invoke('hermes:fs:reconcileDesktopPlugins'),
  adoptDesktopHalf: payload => ipcRenderer.invoke('hermes:fs:adoptDesktopHalf', payload),
  logsRoot: (profile?: string) => ipcRenderer.invoke('hermes:fs:logsRoot', profile),
  renamePath: (targetPath, newName) => ipcRenderer.invoke('hermes:fs:rename', targetPath, newName),
  writeTextFile: (filePath, content) => ipcRenderer.invoke('hermes:fs:writeText', filePath, content),
  trashPath: targetPath => ipcRenderer.invoke('hermes:fs:trash', targetPath),
  pluginFiles: {
    request: (pluginId, labels) => ipcRenderer.invoke('hermes:pluginFiles:request', pluginId, labels),
    grants: pluginId => ipcRenderer.invoke('hermes:pluginFiles:grants', pluginId),
    revoke: (pluginId, folderId) => ipcRenderer.invoke('hermes:pluginFiles:revoke', pluginId, folderId),
    op: (pluginId, request) => ipcRenderer.invoke('hermes:pluginFiles:op', pluginId, request),
    onChanged: callback => {
      const listener = (_event, change) => callback(change)
      ipcRenderer.on('hermes:pluginFiles:changed', listener)

      return () => ipcRenderer.removeListener('hermes:pluginFiles:changed', listener)
    }
  },
  git: {
    worktreeList: repoPath => ipcRenderer.invoke('hermes:git:worktreeList', repoPath),
    worktreeAdd: (repoPath, options) => ipcRenderer.invoke('hermes:git:worktreeAdd', repoPath, options),
    worktreeRemove: (repoPath, worktreePath, options) =>
      ipcRenderer.invoke('hermes:git:worktreeRemove', repoPath, worktreePath, options),
    branchSwitch: (repoPath, branch) => ipcRenderer.invoke('hermes:git:branchSwitch', repoPath, branch),
    branchList: repoPath => ipcRenderer.invoke('hermes:git:branchList', repoPath),
    baseBranchList: repoPath => ipcRenderer.invoke('hermes:git:baseBranchList', repoPath),
    repoStatus: repoPath => ipcRenderer.invoke('hermes:git:repoStatus', repoPath),
    fileDiff: (repoPath, filePath) => ipcRenderer.invoke('hermes:git:fileDiff', repoPath, filePath),
    scanRepos: (roots, options) => ipcRenderer.invoke('hermes:git:scanRepos', roots, options),
    review: {
      list: (repoPath, scope, baseRef) => ipcRenderer.invoke('hermes:git:review:list', repoPath, scope, baseRef),
      diff: (repoPath, filePath, scope, baseRef, staged) =>
        ipcRenderer.invoke('hermes:git:review:diff', repoPath, filePath, scope, baseRef, staged),
      stage: (repoPath, filePath) => ipcRenderer.invoke('hermes:git:review:stage', repoPath, filePath),
      unstage: (repoPath, filePath) => ipcRenderer.invoke('hermes:git:review:unstage', repoPath, filePath),
      revert: (repoPath, filePath) => ipcRenderer.invoke('hermes:git:review:revert', repoPath, filePath),
      revParse: (repoPath, ref) => ipcRenderer.invoke('hermes:git:review:revParse', repoPath, ref),
      commit: (repoPath, message, push) => ipcRenderer.invoke('hermes:git:review:commit', repoPath, message, push),
      commitContext: repoPath => ipcRenderer.invoke('hermes:git:review:commitContext', repoPath),
      push: repoPath => ipcRenderer.invoke('hermes:git:review:push', repoPath),
      shipInfo: repoPath => ipcRenderer.invoke('hermes:git:review:shipInfo', repoPath),
      prList: (repoPath, branches, numbers) =>
        ipcRenderer.invoke('hermes:git:review:prList', repoPath, branches, numbers),
      createPr: repoPath => ipcRenderer.invoke('hermes:git:review:createPr', repoPath)
    }
  },
  terminal: {
    attach: id => ipcRenderer.invoke('hermes:terminal:attach', id),
    cwd: id => ipcRenderer.invoke('hermes:terminal:cwd', id),
    dispose: id => ipcRenderer.invoke('hermes:terminal:dispose', id),
    resize: (id, size) => ipcRenderer.invoke('hermes:terminal:resize', id, size),
    start: options => ipcRenderer.invoke('hermes:terminal:start', options),
    write: (id, data) => ipcRenderer.invoke('hermes:terminal:write', id, data),
    onData: (id, callback) => {
      const channel = `hermes:terminal:${id}:data`
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on(channel, listener)

      return () => ipcRenderer.removeListener(channel, listener)
    },
    onExit: (id, callback) => {
      const channel = `hermes:terminal:${id}:exit`
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on(channel, listener)

      return () => ipcRenderer.removeListener(channel, listener)
    }
  },
  userDevice: {
    ...(launchFlags?.remoteOnlyBackend === true
      ? {
          ripgrep: (action: string) => ipcRenderer.invoke('hermes:light-ripgrep', action),
          tools: (action: string) => ipcRenderer.invoke('hermes:light-tools', action)
        }
      : {}),
    state: () => ipcRenderer.invoke('hermes:user-device:state'),
    setMode: (...args) => ipcRenderer.invoke('hermes:user-device:set-mode', ...args),
    forgetAgent: (agent, renamedTo) => ipcRenderer.invoke('hermes:user-device:forget-agent', agent, renamedTo),
    authorize: (params, agent, consented) =>
      ipcRenderer.invoke('hermes:user-device:authorize', params, agent, consented === true),
    exec: (params, agent) => ipcRenderer.invoke('hermes:user-device:exec', params, agent),
    cancel: (params, agent) => ipcRenderer.invoke('hermes:user-device:cancel', params, agent),
    release: (params, agent) => ipcRenderer.invoke('hermes:user-device:release', params, agent),
    onChanged: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:user-device:changed', listener)

      return () => ipcRenderer.removeListener('hermes:user-device:changed', listener)
    }
  } satisfies UserDeviceBridge,
  onClosePreviewRequested: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:close-preview-requested', listener)

    return () => ipcRenderer.removeListener('hermes:close-preview-requested', listener)
  },
  onPreviewGuestOpenTab: callback => {
    const listener = (_event, request) => callback(request)
    ipcRenderer.on('hermes:preview-guest-open-tab', listener)

    return () => ipcRenderer.removeListener('hermes:preview-guest-open-tab', listener)
  },
  // `inFront` says whether the page behind the popup is; only then may it take the focus.
  onPreviewGuestPopup: inFront => {
    const listener = (_event, guestId) => inFront(guestId) && ipcRenderer.send('hermes:preview-guest-popup', guestId)
    ipcRenderer.on('hermes:preview-guest-popup', listener)

    return () => ipcRenderer.removeListener('hermes:preview-guest-popup', listener)
  },
  onPreviewNav: callback => {
    const listener = (_event, command, requestId?: unknown) => {
      const claimed = callback(command) === true

      if (typeof requestId === 'number') {
        ipcRenderer.send('hermes:preview-nav-result', requestId, claimed)
      }
    }

    ipcRenderer.on('hermes:preview-nav', listener)

    return () => ipcRenderer.removeListener('hermes:preview-nav', listener)
  },
  onOpenFolderRequested: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:open-folder-requested', listener)

    return () => ipcRenderer.removeListener('hermes:open-folder-requested', listener)
  },
  onOpenUpdatesRequested: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:open-updates', listener)

    return () => ipcRenderer.removeListener('hermes:open-updates', listener)
  },
  onDeepLink: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:deep-link', listener)

    return () => ipcRenderer.removeListener('hermes:deep-link', listener)
  },
  signalDeepLinkReady: () => ipcRenderer.invoke('hermes:deep-link-ready'),
  // A pop-out's Sign in to Nous: the main window runs it (electron/cloud-signin-window.ts).
  requestCloudSignIn: () => ipcRenderer.send('hermes:cloud-signin:request'),
  takeCloudSignInRequest: () => ipcRenderer.invoke('hermes:cloud-signin:take'),
  onCloudSignInRequested: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:cloud-signin:start', listener)

    return () => ipcRenderer.removeListener('hermes:cloud-signin:start', listener)
  },
  // The main window's sign-in succeeded: every window hears it (a parked Cloud machine redials).
  cloudSignInDone: () => ipcRenderer.send('hermes:cloud-signin:done'),
  onCloudSignedIn: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:cloud-signin:signed-in', listener)

    return () => ipcRenderer.removeListener('hermes:cloud-signin:signed-in', listener)
  },
  probePluginRepo: payload => ipcRenderer.invoke('hermes:plugin:probe', payload),
  installDesktopPlugin: payload => ipcRenderer.invoke('hermes:plugin:installDesktop', payload),
  followDesktopHalf: payload => ipcRenderer.invoke('hermes:plugin:followDesktopHalf', payload),
  removeDesktopPlugin: payload => ipcRenderer.invoke('hermes:plugin:removeDesktop', payload),
  onWindowStateChanged: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:window-state-changed', listener)

    return () => ipcRenderer.removeListener('hermes:window-state-changed', listener)
  },
  onFocusSession: callback => {
    const listener = (_event, sessionId) => callback(sessionId)
    ipcRenderer.on('hermes:focus-session', listener)

    return () => ipcRenderer.removeListener('hermes:focus-session', listener)
  },
  onNotificationAction: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:notification-action', listener)

    return () => ipcRenderer.removeListener('hermes:notification-action', listener)
  },
  onNotificationActivate: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:notification-activate', listener)

    return () => ipcRenderer.removeListener('hermes:notification-activate', listener)
  },
  onExternalOpenFailed: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:external-open-failed', listener)

    return () => ipcRenderer.removeListener('hermes:external-open-failed', listener)
  },
  onPreviewFileChanged: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:preview-file-changed', listener)

    return () => ipcRenderer.removeListener('hermes:preview-file-changed', listener)
  },
  onBackendExit: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:backend-exit', listener)

    return () => ipcRenderer.removeListener('hermes:backend-exit', listener)
  },
  // Soft gateway-mode apply finished tearing down the primary backend. Renderer
  // should wipe session lists + re-dial without a window reload. `detail.profile`
  // names the one profile whose route moved (a plugin's setProfileBackend);
  // `detail.renamed` is an agent another window renamed.
  onConnectionApplied: callback => {
    const listener = (_event, detail) => callback(detail && typeof detail === 'object' ? detail : {})
    ipcRenderer.on('hermes:connection:applied', listener)

    return () => ipcRenderer.removeListener('hermes:connection:applied', listener)
  },
  onPowerResume: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:power-resume', listener)

    return () => ipcRenderer.removeListener('hermes:power-resume', listener)
  },
  // AC ↔ battery transitions; renderers slow their backstop polls on battery.
  getOnBattery: () => ipcRenderer.invoke('hermes:power-battery:get'),
  onBatteryChanged: callback => {
    const listener = (_event, onBattery) => callback(Boolean(onBattery))
    ipcRenderer.on('hermes:power-battery', listener)

    return () => ipcRenderer.removeListener('hermes:power-battery', listener)
  },
  // Whether the user is at this computer, by the OS idle clock where one is trustworthy.
  presence: {
    get: () => ipcRenderer.invoke('hermes:presence:get'),
    onChange: callback => {
      const listener = (_event, snapshot) => callback(snapshot)
      ipcRenderer.on('hermes:presence', listener)

      return () => ipcRenderer.removeListener('hermes:presence', listener)
    }
  },
  onBootProgress: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:boot-progress', listener)

    return () => ipcRenderer.removeListener('hermes:boot-progress', listener)
  },
  // First-launch bootstrap progress -- emitted by the install.ps1 stage
  // runner in main.ts (apps/desktop/electron/bootstrap-runner.ts).
  // Renderer's install overlay subscribes to live events and queries the
  // current snapshot via getBootstrapState() to recover after a devtools
  // reload mid-bootstrap.
  getBootstrapState: () => ipcRenderer.invoke('hermes:bootstrap:get'),
  probeLocalBackend: () => ipcRenderer.invoke('hermes:local-backend:probe'),
  continueBootstrapLocal: () => ipcRenderer.invoke('hermes:bootstrap:continue-local'),
  recycleBackend: profile => ipcRenderer.invoke('hermes:backend:recycle', profile),
  resetBootstrap: () => ipcRenderer.invoke('hermes:bootstrap:reset'),
  updateHold: {
    recheck: () => ipcRenderer.invoke('hermes:update-hold:recheck'),
    quit: () => ipcRenderer.invoke('hermes:update-hold:quit'),
    startAnyway: (request: { holdId: string; confirmed: true }) =>
      ipcRenderer.invoke('hermes:update-hold:start-anyway', request)
  },
  repairBootstrap: () => ipcRenderer.invoke('hermes:bootstrap:repair'),
  cancelBootstrap: () => ipcRenderer.invoke('hermes:bootstrap:cancel'),
  onBootstrapEvent: callback => {
    const listener = (_event, payload) => callback(payload)
    ipcRenderer.on('hermes:bootstrap:event', listener)

    return () => ipcRenderer.removeListener('hermes:bootstrap:event', listener)
  },
  getVersion: (scope?: { connectionId?: string; profile?: string }) => ipcRenderer.invoke('hermes:version', scope),
  relaunchApp: () => ipcRenderer.invoke('hermes:app:relaunch'),
  getMachineProfile: () => ipcRenderer.invoke('hermes:machine:profile'),
  getRemoteDisplayReason: () => ipcRenderer.invoke('hermes:get-remote-display-reason'),
  uninstall: {
    summary: () => ipcRenderer.invoke('hermes:uninstall:summary'),
    run: mode => ipcRenderer.invoke('hermes:uninstall:run', { mode }),
    openAppsSettings: () => ipcRenderer.invoke('hermes:uninstall:openAppsSettings')
  },
  updates: {
    check: opts => ipcRenderer.invoke('hermes:updates:check', opts),
    apply: opts => ipcRenderer.invoke('hermes:updates:apply', opts),
    setChannel: name => ipcRenderer.invoke('hermes:updates:channel:set', name),
    getPrestage: () => ipcRenderer.invoke('hermes:updates:prestage:get'),
    setPrestage: enabled => ipcRenderer.invoke('hermes:updates:prestage:set', enabled),
    onStatus: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:updates:status', listener)

      return () => ipcRenderer.removeListener('hermes:updates:status', listener)
    },
    onProgress: callback => {
      const listener = (_event, payload) => callback(payload)
      ipcRenderer.on('hermes:updates:progress', listener)

      return () => ipcRenderer.removeListener('hermes:updates:progress', listener)
    },
    takePendingRun: () => ipcRenderer.invoke('hermes:updates:metric:take'),
    ackPendingRun: sent => ipcRenderer.invoke('hermes:updates:metric:ack', sent),
    onPendingRun: callback => {
      const listener = () => callback()
      ipcRenderer.on('hermes:updates:metric:pending', listener)

      return () => ipcRenderer.removeListener('hermes:updates:metric:pending', listener)
    }
  },
  desktopMetrics: {
    setEnabled: (on, profile) => ipcRenderer.invoke('hermes:desktop-metrics:set-enabled', on, profile),
    takeRendererCrashes: () => ipcRenderer.invoke('hermes:desktop-metrics:crash:take'),
    ackRendererCrashes: sent => ipcRenderer.invoke('hermes:desktop-metrics:crash:ack', sent)
  },
  themes: {
    fetchMarketplace: id => ipcRenderer.invoke('hermes:vscode-theme:fetch', id),
    searchMarketplace: query => ipcRenderer.invoke('hermes:vscode-theme:search', query)
  },
  // Find-in-page (Ctrl/Cmd+F): delegates to Electron's
  // webContents.findInPage on the IPC sender's window so a Cmd+F pressed
  // in a secondary session window searches THAT window, not the primary.
  // `onFoundInPage` returns the unsubscribe fn; the renderer wires it via
  // `initFindInPageListener` in store/find-in-page.ts and tears it down
  // when the FindBar unmounts.
  findInPage: (query, options) => ipcRenderer.invoke('hermes:find-in-page', query, options),
  stopFindInPage: () => ipcRenderer.invoke('hermes:stop-find-in-page'),
  onFoundInPage: callback => {
    const listener = (_event, result) => callback(result)
    ipcRenderer.on('hermes:found-in-page', listener)

    return () => ipcRenderer.removeListener('hermes:found-in-page', listener)
  },
  // Main-process `before-input-event` forwards Ctrl/Cmd+F here so renderer
  // can open the FindBar even when the GTK compositor has already grabbed
  // the chord at the windowing layer (#81727).
  onOpenFindBarRequested: callback => {
    const listener = () => callback()
    ipcRenderer.on('hermes:open-find-bar', listener)

    return () => ipcRenderer.removeListener('hermes:open-find-bar', listener)
  }
})