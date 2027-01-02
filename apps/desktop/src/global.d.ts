import type { GatewayWsUrlResult } from '@hermes/shared'
import type { HermesSkin } from '@hermes/shared/skin'
import type { TranslucencyState } from '@hermes/shared/translucency'

import type { AppQuestionEvent, AppQuestionReply } from '../electron/app-question'
import type { ChallengeOutcome } from '../electron/challenge-window'
import type { CloudMachinesBridge } from '../electron/cloud-machines-types'
import type { ScreenshotApi } from '../electron/command-screenshot-types'
import type { RemoteLaunchTarget } from '../electron/feature-flags'
import type { GatewayServiceBridge } from '../electron/gateway-service-types'
import type { HudModifierApi } from '../electron/hud-modifier-types'
import type { LocalAgentBridge } from '../electron/local-agent/types'
import type { MachineProfile } from '../electron/machine-profile'
import type { HermesNotification } from '../electron/notification-types'
import type { KeepAwakeMode } from '../electron/power-save'
import type { PresenceSnapshot } from '../electron/presence'
import type { PageKeyEvent } from '../electron/preview-guest-keys'
import type { PreviewLeaveEvent, PreviewNavigationNotice } from '../electron/preview-guest-leave-question'
import type { PreviewPermissionEvent } from '../electron/preview-guest-permissions'
import type { PreviewPrintNotice, PrintAsker } from '../electron/preview-guest-print'
import type { PreviewSignInAnswer, PreviewSignInEvent } from '../electron/preview-guest-sign-in'
import type { PageIconEvent } from '../electron/preview-page-icon'
import type { QuickEntryWindowCaptureResult, QuickEntryWindowList } from '../electron/quick-entry-window-picker'
import type { UpdateHoldWire } from '../electron/update-hold-types'
import type { UpdateRunReport } from '../electron/updater/update-metrics'
import type { UserDeviceBridge } from '../electron/user-device/bridge-types'
import type { DialedGateway } from '../electron/user-device/target'
import type { WindowSizeMode } from '../electron/window-size-types'

import type { DesktopSyncReceipt } from './lib/sync-receipt'
import type { UiPreferencesBridge } from './lib/ui-preferences/sync'
import type { WakeIndicatorState } from './lib/wake-indicator'
import type {
  PetOverlayBounds,
  PetOverlayControl,
  PetOverlayOpenRequest,
  PetOverlayStatePayload
} from './store/pet-overlay'
import type {
  QuickEntryStatePush,
  QuickEntryStatus,
  QuickEntrySubmitPayload,
  QuickEntrySubmitResult
} from './store/quick-entry'
import type { UpdateActiveWorkUnit } from './types/hermes'

export {}

export type DesktopMachineProfile = MachineProfile

declare global {
  interface Window {
    hermesDesktop: {
      // Resolve a backend connection. Omit `profile` (or pass the primary) for
      // the window's backend; pass a named profile to dial/reuse that profile's
      // cached gateway descriptor.
      /** `wake`: the user's own reconnect, which may re-ask a refused Cloud sign-in. */
      getConnection: (profile?: string | null, opts?: { wake?: boolean }) => Promise<HermesConnection>
      // Registry-scoped backend resolution: dial (connectionId, profile). An
      // empty/local connectionId delegates to the legacy getConnection path.
      getConnectionFor?: (payload: {
        connectionId?: null | string
        profile?: null | string
        /** True only for the user's own open (the store's foreground dial): the one dial that may
         *  wake a sleeping Hermes Cloud machine. Every other caller (reconnects, probes, boot,
         *  plugins, voice) leaves it unset and never wakes one. */
        wake?: boolean
      }) => Promise<HermesConnection>
      // Registry-scoped fresh WS URL (same result contract as getGatewayWsUrl).
      getGatewayWsUrlFor?: (
        payload: {
          connectionId?: null | string
          profile?: null | string
          /** The store's dial says whether it is the user's own open (true) or automatic (false):
           *  an automatic one never wakes a sleeping Hermes Cloud machine, and only the user's own
           *  reconnect may re-ask a refused Cloud sign-in. */
          wake?: boolean
        },
        options?: { signal?: AbortSignal }
      ) => Promise<GatewayWsUrlResult>
      // One-use plugin socket target: a local-gateway URL string (Electron attaches its native
      // grant as a header), a `{ url, protocols }` ticketed subprotocol dial (browser Webapp),
      // null to stay on HTTP polling, or `{ refused: 'permission' }` on an explicit permission
      // refusal. Any other failure rejects.
      getPluginWsUrl?: (payload: {
        connectionId?: null | string
        path: string
        pluginId: string
        profile?: null | string
      }) => Promise<null | string | { protocols: string[]; url: string } | { refused: 'permission' }>
      // One-use voice stream socket URL whose ticket opens that stream alone,
      // for a host whose gateway ticket opens only `/api/ws` (the browser-hosted
      // Desktop). Absent where the gateway URL's own credential opens the stream.
      getAudioWsUrl?: (payload: {
        connectionId?: null | string
        path: '/api/audio/speak-stream' | '/api/audio/transcribe-stream'
        profile?: null | string
      }) => Promise<string>
      // Union agent roster across every registered connection.
      getAgentRoster?: () => Promise<DesktopAgentRoster>
      // A source the last roster enumeration deferred became enumerable (a cold-start Hermes
      // Cloud listing confirmed its machine awake after the wait timed out). Consumers re-pull
      // `getAgentRoster` now; absent on hosts that never defer.
      onAgentRosterChanged?: (callback: () => void) => () => void
      // Credential-free routes across the union connection registry. The
      // optional profile list is used only by the single-local v1 fallback;
      // endpoint and auth material never crosses the IPC boundary.
      getProfileRoutes: (profiles: string[], connectionId?: string) => Promise<DesktopPluginProfileRoute[]>
      // Loopback origin serving the YouTube player wrapper (packaged file:// renderer).
      getEmbedHostOrigin?: () => Promise<string>
      relayOwnerId?: () => Promise<string>
      // Reconnect-after-wake recovery: liveness-probe the cached PRIMARY backend
      // and drop it if a remote one has gone unreachable, so the next
      // getConnection() rebuilds a reachable descriptor instead of the renderer
      // re-dialing a dead remote forever. No-op for local backends (they
      // self-heal via the child 'exit' handler). `rebuilt` is true when a stale
      // remote cache was dropped.
      /** Let the next connect to this saved SSH machine start its stopped gateway. Absent in the Webapp. */
      startSshGateway?: (connectionId: string) => Promise<void>
      revalidateConnection: (opts?: { connectionId?: null | string; force?: boolean; primary?: boolean }) => Promise<{ ok: boolean; rebuilt: boolean }>
      getGatewayWsUrl: (
        profile?: null | string,
        options?: { signal?: AbortSignal; wake?: boolean }
      ) => Promise<GatewayWsUrlResult>
      // Browser host only: before a pick routes `profile`, re-read the served
      // set when its cached answer does not serve that profile. Bounded, and
      // never rejects: on a timeout or failure the cached set stands.
      refreshServedProfile?: (profile: string) => Promise<void>
      // Open (or focus) a standalone OS window for a single chat session so
      // the user can work with multiple chats side by side. Returns ok:false
      // with an error code when the sessionId is empty/invalid. `watch` opens
      // a spectator window (lazy resume — no agent build) for live-streaming
      // a running subagent's session.
      openSessionWindow: (
        sessionId: string,
        opts?: { connectionId?: null | string; profile?: null | string; watch?: boolean }
      ) => Promise<{ ok: boolean; error?: string }>
      // Resume this session in the user's own terminal emulator (`hermes --tui
      // --resume <id>`) — the external terminal, not the in-app pane.
      openSessionInTerminal?: (
        sessionId: string,
        opts?: { cwd?: string; profile?: string }
      ) => Promise<{ ok: boolean; error?: string }>
      // Open a new full-chrome app window — a peer instance of the primary that
      // renders the complete app on an explicit connection/profile, or inherits
      // the calling window's route when no options are supplied.
      openWindow: (options?: DesktopProfileRoute) => Promise<{ ok: boolean; error?: string }>
      // Pop the in-app Browser (webview + address bar) into its own OS window.
      // `tabId` is the `$previewTabs` id; closing the window fires
      // `onBrowserPopoutClosed` so the caller can dock the tab again.
      openBrowserWindow?: (tabId: string) => Promise<{ ok: boolean; error?: string }>
      // Cross-window renderer relay (pop-out Browser ↔ chat windows). Electron
      // main relays opaque payloads to the other Hermes renderer windows;
      // renderer code keeps the destination exact and rejects anything not
      // addressed to its window.
      windowRelay?: {
        send: (payload: unknown) => void
        onMessage: (callback: (payload: unknown) => void) => () => void
      }
      onBrowserPopoutClosed?: (callback: (tabId: string) => void) => () => void
      // Claim a one-shot cross-window ambient cue (turn-end sound / spoken
      // reply). Resolves true for the first window to claim a key, false for
      // peers — so N open windows don't all fire the same cue.
      claimAmbientCue: (key: string) => Promise<boolean>
      // Renderer-drawn min/max/close (Windows, Linux and WSLg; `custom` is true there and
      // false on macOS, which keeps its native traffic lights), sent over
      // hermes:window-control.
      windowControls: {
        custom: boolean
        minimize: () => void
        toggleMaximize: () => void
        close: () => void
      }
      wakeIndicator?: {
        getState: () => Promise<WakeIndicatorState>
        setState: (state: WakeIndicatorState) => void
        onState: (callback: (state: WakeIndicatorState) => void) => () => void
      }
      chatOnboarding?: {
        size: (mode: WindowSizeMode) => void
      }
      // The pop-out pet overlay: a transparent always-on-top window hosting only
      // the mascot. The main renderer drives it (open/close/drag + state push);
      // the overlay sends control messages back (pop-in, composer submit).
      petOverlay?: {
        open: (request: PetOverlayOpenRequest) => Promise<{ ok: boolean; bounds?: PetOverlayBounds }>
        close: () => Promise<{ ok: boolean }>
        setBounds: (bounds: PetOverlayBounds) => void
        setIgnoreMouse: (ignore: boolean) => void
        setFocusable: (focusable: boolean) => void
        pushState: (payload: PetOverlayStatePayload) => void
        control: (payload: PetOverlayControl) => void
        onState: (callback: (payload: PetOverlayStatePayload) => void) => () => void
        onControl: (callback: (payload: PetOverlayControl) => void) => () => void
      }
      // HUD mode: the chrome-free floating chat. A FULL app renderer with its
      // own gateway (like an instance window), sized and skinned as a floating
      // bar — so it mounts the real composer rather than a lookalike. Main
      // owns the window; `onChanged` keeps every window's toggle truthful.
      hud?: {
        nativeDrag: boolean
        windowing?: {
          clientPlacement: boolean
          controlDrag: boolean
          nativeDrag: boolean
          solid: boolean
          workspaceTransfer: boolean
        }
        open: (request?: { sessionId?: null | string; profile?: null | string }) => Promise<{ ok: boolean }>
        close: () => Promise<{ ok: boolean }>
        setIgnoreMouse: (ignore: boolean) => void
        beginMove: () => void
        endMove: () => void
        moveBy: (delta: { width: number; height: number }) => void
        setWorkspaceTransfer?: (transferring: boolean) => void
        setBounds: (bounds: { x: number; y: number; width: number; height: number }) => void
        resetLayout: () => Promise<{ ok: boolean }>
        setFrost: (showing: boolean) => Promise<{ ok: boolean }>
        setSession: (sessionId: null | string) => void
        onGoto: (callback: (sessionId: string) => void) => () => void
        onChanged: (callback: (state: { open: boolean; sessionId: null | string }) => void) => () => void
        onCursor: (callback: (point: { x: number; y: number } | null) => void) => () => void
        onGameOverlay: (callback: (state: { active: boolean; app: string }) => void) => () => void
      }
      // macOS native screenshot gesture; absent on other platforms.
      screenshot?: ScreenshotApi
      hudModifier?: HudModifierApi
      // Quick Entry: a global-hotkey mini composer window. Main owns the OS
      // shortcut registration + the persisted preference (it must restore the
      // shortcut on a cold launch without the renderer visiting Settings), so
      // the renderer reads/writes it here and adopts the authoritative reply.
      quickEntry?: {
        getSettings: () => Promise<QuickEntryStatus>
        // Returns the resulting state — including `registered: false` +
        // `error: 'taken'` when another app already owns the chord, so a failed
        // registration surfaces in Settings instead of failing silently.
        setSettings: (patch: { enabled?: boolean; shortcut?: string }) => Promise<QuickEntryStatus>
        // Quick window → main: send this payload (main forwards it to the
        // primary renderer, which routes it to the target session and submits
        // through the normal prompt path) and hide.
        submit: (payload: QuickEntrySubmitPayload) => Promise<QuickEntrySubmitResult>
        ackSubmit: (correlationId: string, result: QuickEntrySubmitResult) => void
        // Quick window → main: hide without sending (Escape / blur).
        dismiss: () => void
        // Quick window only: other apps' windows by name, a capture of the one
        // picked (owner-bound, single-use), and dropping a removed capture.
        listWindows: () => Promise<QuickEntryWindowList>
        captureWindow: (choiceId: string) => Promise<QuickEntryWindowCaptureResult>
        releaseWindow: (attachmentId: string) => Promise<void>
        // Primary renderer → main → quick window: gateway connection state +
        // the recent-session options. Main caches the latest push and replays
        // it to a quick window spawned later.
        pushState: (payload: QuickEntryStatePush) => void
        // Quick window subscribes to those pushes.
        onState: (callback: (payload: QuickEntryStatePush) => void) => () => void
        // Primary renderer subscribes to submits captured by the quick window.
        onSubmit: (
          callback: (payload: (QuickEntrySubmitPayload & { correlationId: string }) | string) => void
        ) => () => void
        // Quick window subscribes to "you were just summoned" so it can reset
        // its draft and re-focus the input on every open.
        onShown: (callback: () => void) => () => void
        // Quick window subscribes to the outcome of a submit whose relay timed
        // out (delivery is unknown until this arrives).
        onLateResult: (
          callback: (payload: { correlationId: string; result: QuickEntrySubmitResult }) => void
        ) => () => void
      }
      getBootProgress: () => Promise<DesktopBootProgress>
      getConnectionConfig: (profile?: null | string) => Promise<DesktopConnectionConfig>
      // What a source without a saved connection resolves to now: 'local', its URL, or its SSH target.
      // Desktop only: the Webapp's own source is the gateway serving it.
      transferSource?: (profile?: null | string) => Promise<string>
      saveConnectionConfig: (payload: DesktopConnectionConfigInput) => Promise<DesktopConnectionConfig>
      /** Light preflights in selection order. Only the picker can receive a failed pick. */
      applyConnectionConfig(payload: DesktopConnectionConfigInput & { cloudSelection: DesktopCloudAgent[] }): Promise<DesktopConnectionConfig | { failedPick: number }>
      applyConnectionConfig(payload: DesktopConnectionConfigInput): Promise<DesktopConnectionConfig>
      testConnectionConfig: (payload: DesktopConnectionConfigInput) => Promise<DesktopConnectionTestResult>
      // Plugin SDK host.setProfileBackend / clearProfileBackend. Main confirms
      // natively; `confirm*` asks first and returns a one-time grant.
      setProfileBackend?: (payload: DesktopProfileBackendInput) => Promise<{ applied: boolean }>
      confirmSetProfileBackend?: (payload: DesktopProfileBackendTarget) => Promise<DesktopProfileBackendConfirm>
      clearProfileBackend?: (payload: DesktopProfileBackendTarget & { grant?: string }) => Promise<{ applied: boolean }>
      confirmClearProfileBackend?: (payload: DesktopProfileBackendTarget) => Promise<DesktopProfileBackendConfirm>
      // Opt-in OS-keychain encryption for stored gateway secrets (default
      // off). `get` never touches the OS keychain; `set` re-encodes stored
      // secrets and can throw when the keychain is unusable.
      getSecretStorageEncryption?: () => Promise<{ on: boolean }>
      setSecretStorageEncryption?: (on: boolean) => Promise<{ on: boolean }>
      // v2 multi-connection registry: named agent sources, all persisted
      // together (local + any number of remote/cloud/ssh instances).
      connections?: {
        list: () => Promise<DesktopConnectionsRegistry>
        /** SSH machines Desktop would refuse to update right now, by connection id. */
        updateBlockers?: () => Promise<Record<string, DesktopMachineUpdateBlocker>>
        save: (
          payload: DesktopRegistryConnectionInput
        ) => Promise<{ ok: boolean; connection: DesktopRegistryConnection; registry: DesktopConnectionsRegistry }>
        remove: (id: string) => Promise<{ ok: boolean; registry: DesktopConnectionsRegistry }>
        setPrimary: (id: string) => Promise<{ ok: boolean; registry: DesktopConnectionsRegistry }>
        setLaunchMode?: (
          mode: 'last-used' | 'primary'
        ) => Promise<{ ok: boolean; registry: DesktopConnectionsRegistry }>
        setLastUsed?: (id: string) => Promise<{ ok: boolean; registry: DesktopConnectionsRegistry }>
        test: (id: string) => Promise<DesktopConnectionTestResult>
        // Drain/update/restore one Desktop-managed SSH install. External URL
        // and cloud sources are refused without touching their processes.
        updateManaged?: (id: string) => Promise<DesktopManagedConnectionUpdateResult>
        // Fan out `hermes update` to every eligible registered connection;
        // cloud entries are skipped (platform-managed), each row independent.
        // excludeIds skips connections the caller updates through another
        // path (the everything-update flow's active backend + local client);
        // onlyTargets limits the fan-out to the rows a confirm dialog listed, each bound to
        // the endpoint it named (connectionTargetKey); a row since pointed elsewhere is refused
        // with reason 'target-changed'.
        updateAll?: (options?: {
          excludeIds?: string[]
          onlyTargets?: { id: string; target: string }[]
        }) => Promise<{ ok: boolean; results: DesktopConnectionUpdateResult[] }>
        // Registry lifecycle push: fired when a connection is removed or
        // materially edited so the renderer can dispose (and re-dial) the
        // secondary gateways scoped to it. Optional: older Electron mains
        // don't emit it.
        onChanged?: (
          callback: (payload: { connectionId: string; reason: 'removed' | 'saved' | 'signed-in' | 'updated' }) => void
        ) => () => void
        // After 'signed-in': this window dials that machine on the confirmed login from now on.
        adoptSignIn?: (id: string) => Promise<void>
      }
      sshConfigHosts: () => Promise<DesktopSshHostsResult>
      sshResolveHost: (host: string) => Promise<DesktopSshResolveResult>
      probeConnectionConfig: (remoteUrl: string) => Promise<DesktopConnectionProbeResult>
      oauthLoginConnectionConfig: (remoteUrl: string, options?: DesktopOauthLoginOptions) => Promise<DesktopOauthLoginResult>
      onRemoteLogout?: (callback: (id: string) => void) => () => void
      oauthLogoutConnectionConfig: (remoteUrl: string) => Promise<DesktopOauthLogoutResult>
      // Hermes Cloud: one system-browser sign-in powers discovery + silent
      // per-agent sign-in (portal token exchange). `agentId` is an optional
      // hint; main honours it only when it matches portal discovery.
      cloud: {
        status: () => Promise<DesktopCloudStatus>
        // Resolves when the browser flow ends; `cancelled` = Deny or cancelLogin.
        login: () => Promise<DesktopCloudStatus & { ok: boolean; cancelled?: boolean }>
        // Abort the pending browser sign-in (it then resolves as cancelled).
        cancelLogin: () => Promise<{ cancelled: boolean }>
        // The pending sign-in's browser URL, for a "copy link" fallback.
        loginUrl: () => Promise<{ url: string | null }>
        logout: () => Promise<DesktopCloudStatus & { ok: boolean }>
        // `org` picks a team for the Webapp's gateway-side discovery; Desktop ignores it.
        discover: (org?: string) => Promise<DesktopCloudDiscoverResult>
        agentSignIn: (dashboardUrl: string, agentId?: string) => Promise<DesktopCloudAgentSignInResult>
        // Every Nous account the attached gateway holds and its machines (electron/cloud-machines-types.ts).
        // The Webapp's browser bridge sets the renderer REST client here; native Desktop resolves the
        // same client through cloudMachinesBridge() (src/app/settings/cloud-machines-state.ts).
        machines?: CloudMachinesBridge
      }
      profile: {
        getDefault: () => Promise<DesktopProfileRoute | null>
        setDefault: (route: DesktopProfileRoute) => Promise<DesktopProfileRoute>
        // `change` says whether a user chose a new default, or a rename/delete rewrote the saved one.
        onDefaultChanged: (
          callback: (route: DesktopProfileRoute | null, change?: DesktopDefaultProfileChange) => void
        ) => () => void
        get: () => Promise<DesktopActiveProfile>
        // Remembers last use without interrupting a live workspace switch or
        // replacing an explicit default route.
        remember: (name: string | null) => Promise<DesktopActiveProfile>
        // Main keeps each connection's last-used profile so it boots a remote primary on it:
        // one-time import of this window's earlier record, then one change at a time.
        importConnections?: (record: Record<string, string>) => Promise<void>
        rememberConnection?: (connectionId: string, profile: string) => Promise<void>
        // Persists the desktop's profile choice and relaunches the local
        // backend under the new HERMES_HOME (reloads the window). Pass null to
        // clear the preference.
        set: (name: string | null) => Promise<DesktopActiveProfile>
        // Save a profile archive from the gateway that owns it on this computer: Electron asks where
        // (null when canceled) and streams it there, the browser host triggers a browser download.
        downloadArchive?: (
          name: string,
          options?: { connectionId?: null | string; extraFiles?: Record<string, string>; title?: string }
        ) => Promise<null | { filename: string; path?: string }>
      }
      api: <T>(request: HermesApiRequest) => Promise<T>
      notify: (payload: HermesNotification) => Promise<boolean>
      /** The chat of this runtime session is on screen: close its OS notifications. Missing on older shells. */
      notifySeen?: (sessionId: string) => Promise<void>
      /** Whether main can show an OS notification at all (`hermes:notify` answers false when not). Missing
       *  on an older preload and in a browser. */
      notifySupported?: () => Promise<boolean>
      /** Whether the desktop is in Do Not Disturb. Linux app only. */
      doNotDisturb?: () => Promise<boolean>
      /** Launch -> ready ms for the first caller per app launch, null afterwards. Absent on older shells. */
      claimStartupLatency?: () => Promise<null | number>
      gatewayConnected?: () => void
      requestMicrophoneAccess: () => Promise<boolean>
      /** read_window_below tool: metadata for the OS window directly underneath this one (never pixels). */
      readWindowBelow?: () => Promise<{
        frontmost: { app: string; title: string } | null
        note?: string
        platform: string
        window: {
          app: string
          bounds: { height: number; width: number; x: number; y: number }
          id: number
          title: string
        } | null
      } | null>
      readFileDataUrl: (filePath: string, mode?: 'automatic') => Promise<string | HermesReadFileErrorResult>
      /** Remote non-image attach: higher dedicated cap than preview/Settings default. */
      readFileDataUrlForAttach?: (filePath: string) => Promise<string | HermesReadFileErrorResult>
      /** Upload an image or clip on this machine to the gateway's chat staging route. Main reads and
       *  streams the file, so its bytes never cross IPC. Absent, or refused as "No handler registered",
       *  on an older shell. */
      uploadLocalFile?: <T>(request: HermesLocalFileUploadRequest) => Promise<T>
      /** Settings → Chat: max size for local files loaded as data URLs (attach/preview). */
      dataUrlReadMax?: {
        get: () => Promise<{ defaultMaxMb: number; maxBytes: number; maxMb: number }>
        set: (maxMb: number) => Promise<{ defaultMaxMb: number; maxBytes: number; maxMb: number }>
      }
      readFileText: (
        filePath: string,
        options?: { automatic?: boolean; full?: boolean; workspaceRoot?: string }
      ) => Promise<HermesReadFileTextResult | HermesReadFileErrorResult>
      /** Full-source read for runtime desktop plugins (readFileText truncates
       *  at the default preview cap unless `{ full: true }`). Absent on older
       *  shells — callers fall back to readFileText and must reject `truncated`. */
      readPluginSource?: (filePath: string) => Promise<HermesReadFileTextResult>
      selectPaths: (options?: HermesSelectPathsOptions) => Promise<string[]>
      /** Native save dialog; returns the chosen path or null on cancel. */
      selectSavePath?: (options?: {
        defaultPath?: string
        filters?: Array<{ extensions: string[]; name: string }>
        title?: string
      }) => Promise<null | string>
      /** Save dialog + main-process write of renderer-supplied text (/save; the gateway may be remote). */
      saveTextFileAs?: (request: {
        content: string
        defaultPath?: string
        filters?: Array<{ extensions: string[]; name: string }>
        title?: string
      }) => Promise<{ canceled?: boolean; path?: string; saved: boolean }>
      writeClipboard: (text: string) => Promise<boolean>
      readClipboard: () => Promise<string>
      saveGatewayFile?: (payload: {
        connectionId?: null | string
        /** A route that serves this file from the host that wrote it (an allow-listed
         *  `/api/ops/...` download), read instead of the workspace's `/api/fs/download`. */
        downloadPath?: string
        path: string
        profile?: null | string
        sessionId?: string
        suggestedName?: string
      }) => Promise<{
        canceled?: boolean
        path?: string
        saved: boolean
      }>
      /** Browser media elements need an authenticated HTTP source, not Electron's custom protocol. */
      getGatewayFileStreamUrl?: (payload: {
        connectionId?: null | string
        path: string
        profile?: null | string
        /** The chat the clip belongs to: its `/workspace` is that session's sandbox. */
        sessionId?: string
      }) => Promise<string>
      saveImageFromUrl: (url: string) => Promise<boolean>
      /** Edit verb against the window's focused element (the custom context
       *  menu's Cut/Copy/Paste/Select all). */
      contextMenuEdit?: (command: 'copy' | 'cut' | 'paste' | 'selectAll') => Promise<void>
      /** Copy the image under the LAST context-menu gesture (Chromium tracks
       *  its coordinates on the main-process context-menu event). */
      contextMenuCopyImage?: () => Promise<void>
      /** Replace the misspelled word or add it to the dictionary. */
      contextMenuSpellcheck?: (action: { kind: 'add' | 'replace'; word: string }) => Promise<void>
      /** Add a word to the spell-check dictionary of a webview guest's
       *  session (the tag exposes no session API). */
      contextMenuGuestAddWord?: (payload: { webContentsId: number; word: string }) => Promise<void>
      /** Add/remove ONE validated word in this window's spell-check
       *  dictionary (`host.spellcheck`); resolves main's verdict. */
      spellcheckDictionary?: (op: 'add' | 'remove', word: string) => Promise<boolean>
      /** Spell-check facts for the gesture that opened the current menu;
       *  fires shortly after the DOM contextmenu event. */
      onContextMenuSpellcheck?: (
        callback: (payload: { misspelledWord: string; suggestions: string[] }) => void
      ) => () => void
      saveImageBuffer: (data: ArrayBuffer | Uint8Array, ext: string, name?: string) => Promise<string>
      /** Crop the in-app browser guest. `rect` is CSS pixels in the page viewport. */
      capturePreview?: (payload: {
        rect?: { height: number; width: number; x: number; y: number }
        viewport?: { height: number; width: number }
        webContentsId: number
      }) => Promise<string>
      savePastedText: (text: string) => Promise<string>
      saveClipboardImage: () => Promise<string>
      /** The clipboard holds a copied file that is not on this computer (Remote Desktop). Native
       *  app only: a browser cannot tell. */
      clipboardHoldsPathlessFile?: () => Promise<boolean>
      getPathForFile: (file: File) => string
      /** Browser-hosted drag/drop stages File bytes in authenticated,
       *  profile-scoped host storage. Native shells already expose real paths. */
      stageFileForAttach?: (file: File) => Promise<string>
      /** Source ownership returned when this browser stages a file on its host. */
      getStagedFileForAttach?: (path: string) => HermesStagedUpload | undefined
      /** Browser-picked display name; never replaces the host path or source identity. */
      getStagedFileDisplayName?: (path: string) => string | undefined
      /** Webapp: MIME of an audio/video clip already staged on the server (/api/chat/media-upload). */
      getStagedMediaMime?: (path: string) => string | undefined
      normalizePreviewTarget: (target: string, baseDir?: string, mode?: 'automatic') => Promise<HermesPreviewTarget | null>
      /** Resolves to `HermesReadFileErrorResult` when the watched file was
       *  already gone at call time (a restored tab probing a deleted path) —
       *  structured data instead of a rejection, matching the read handlers. */
      watchPreviewFile: (
        url: string,
        options?: HermesPreviewWatchOptions
      ) => Promise<HermesPreviewWatch | HermesReadFileErrorResult>
      /** Watch a directory for entry churn (disk-plugin door); same watcher
       *  registry + onPreviewFileChanged channel as watchPreviewFile. Optional:
       *  older Electron shells predate it and fall back to the readdir poll. */
      watchDirectory?: (dir: string) => Promise<HermesPreviewWatch>
      stopPreviewFileWatch: (id: string) => Promise<boolean>
      setActiveWork?: (payload: HermesActiveWork) => void
      /** Quitting, closing or updating would lose something (electron/app-question.ts). */
      onAppQuestion?: (callback: (question: AppQuestionEvent) => void) => () => void
      replyToAppQuestion?: (id: number, reply: AppQuestionReply) => void
      /** Bounded functional stream deadlines; does not enable hidden-window painting. */
      scheduleStreamWorkWake?: (token: string, delayMs: number | null) => void
      onStreamWorkWake?: (callback: (token: string) => void) => () => void
      setTitleBarTheme?: (payload: HermesTitleBarTheme) => void
      setNativeTheme?: (mode: 'dark' | 'light' | 'system') => void
      /** Main-process fact: this OS can back glass with a native material. */
      glassSupported?: boolean
      /** Main-process fact: this OS can do any translucency at all (not Linux). */
      translucencySupported?: boolean
      /** Feature flag: the local-models UI is enabled. */
      localModelsEnabled?: boolean
      /** Artifact capability, not a restriction on opted-in device tools. */
      remoteOnlyBackend?: boolean
      /** Dev-only launch flag (`--fresh-install`, unpackaged builds): onboarding treats this launch as a fresh install. */
      assumeFreshInstall?: boolean
      /** Main-process fact: this app launch's id, the same in every window until the app quits. */
      launchId?: string
      /** Main-process fact: the profile this machine serves the window's first connection as. Null when
       *  that connection is to another machine. */
      localProfile?: null | string
      remoteLaunch?: null | RemoteLaunchTarget
      /** Sanitized local `display.skin`, available before any gateway connects. */
      localSkin?: { profile: string; skin: HermesSkin } | null
      /** This machine's shared UI preferences store (#145213): preload IPC natively,
       *  `/api/ui-preferences` on the Webapp. */
      uiPreferences?: UiPreferencesBridge
      setTranslucency?: (payload: TranslucencyState) => void
      setKeepAwake?: (mode: KeepAwakeMode) => void
      onKeepAwakeOffer?: (callback: () => void) => () => void
      minimizeToTray?: {
        get: () => Promise<{ enabled: boolean; available: boolean }>
        set: (on: boolean) => Promise<{ enabled: boolean; available: boolean }>
        onChanged: (callback: (status: { enabled: boolean; available: boolean }) => void) => () => void
      }
      gatewayService?: GatewayServiceBridge
      localAgent?: LocalAgentBridge
      setDisableF12?: (blocked: boolean) => void
      setF12ShortcutActive?: (active: boolean) => void
      /** Tell main whether this window's plain F11 belongs to a renderer handler
       *  (a saved combo, keybind recording, or the focused integrated terminal). */
      setF11ShortcutActive?: (active: boolean) => void
      /** Tell main whether this window's archive undo should claim ⌘Z. */
      setArchiveUndoShortcutActive?: (active: boolean) => void
      /** macOS Edit → Undo (tagged `menu`) and the claimed ⌘Z: run the archive restore. */
      onUndoShortcut?: (callback: (source?: 'menu') => void) => () => void
      /** Tell main whether focus sits in a file preview body that owns Edit → Select All. */
      setPreviewSelectAllActive?: (active: boolean) => void
      /** Edit → Select All (macOS ⌘A) while this window claimed it: select the focused preview body. */
      onPreviewSelectAll?: (callback: () => void) => () => void
      onF12Shortcut?: (
        callback: (input: {
          alt?: boolean
          code?: string
          control?: boolean
          key: string
          meta?: boolean
          repeat?: boolean
          shift?: boolean
        }) => void
      ) => () => void
      /** A plain F11 the preview guest saw while this window's renderer owns it. */
      onF11Shortcut?: (
        callback: (input: {
          alt?: boolean
          code?: string
          control?: boolean
          key: string
          meta?: boolean
          repeat?: boolean
          shift?: boolean
        }) => void
      ) => () => void
      setPreviewShortcutActive?: (active: boolean) => void
      /** Tell main a preview guest is off screen, so focused-guest gestures skip it. */
      setPreviewGuestHidden?: (webContentsId: number, hidden: boolean) => void
      /** The machine of the agent this guest's tab belongs to; undefined while that is not known. */
      setPreviewGuestMachine?: (webContentsId: number, machine: string | undefined, tabId: string) => void
      /** Wake only this window's preview guest while an automation script is pending. */
      beginPreviewGuestActivity?: (webContentsId: number) => Promise<number>
      endPreviewGuestActivity?: (token: number) => Promise<void>
      executePreviewGuestScript?: (token: number, code: string) => Promise<unknown>
      /** A page in this window's in-app Browser asks for an HTTP password (or stopped asking). */
      onPreviewSignIn?: (callback: (event: PreviewSignInEvent) => void) => () => void
      /** Null is the user's Cancel, `unseen` a hidden tab's own answer. The password goes to the site's server and nowhere else. */
      answerPreviewSignIn?: (
        webContentsId: number,
        id: number,
        reply: PreviewSignInAnswer
      ) => Promise<void>
      /** A page in this window's in-app Browser has unsaved changes and stayed where it was. */
      onPreviewLeave?: (callback: (event: PreviewLeaveEvent) => void) => () => void
      /** Before a page of this window's in-app Browser is saved as a PDF: false while another save of it is open. */
      startPreviewPrint?: (webContentsId: number, by: PrintAsker) => Promise<boolean>
      /** How that save goes on (electron/preview-guest-print.ts). */
      notePreviewPrint?: (webContentsId: number, notice: PreviewPrintNotice) => void
      /** The user pressed a shortcut in a page of this window's in-app Browser, and the page left it alone. */
      onPreviewPageKey?: (callback: (event: PageKeyEvent) => void) => () => void
      /** The site icon of a page in this window's in-app Browser. */
      onPreviewPageIcon?: (callback: (event: PageIconEvent) => void) => () => void
      /** This window is about to send a page somewhere; naming a question the user answered lets it go. */
      announcePreviewNavigation?: (webContentsId: number, notice: PreviewNavigationNotice) => void
      /** Leave, on a Back or Forward. False when that page is no longer in the tab's history. */
      repeatPreviewStep?: (webContentsId: number, question: number) => Promise<boolean>
      /** Whether one of these Browser pages would ask to stay. Asking does not send them anywhere. */
      previewPagesUnsaved?: (webContentsIds: number[], poppedTabIds: string[]) => Promise<boolean>
      /** A page in this window's in-app Browser asks for the camera or microphone, was given it, or is done. */
      onPreviewPermission?: (callback: (event: PreviewPermissionEvent) => void) => () => void
      /** The user's own answer; null when the prompt could not be shown. */
      answerPreviewPermission?: (webContentsId: number, id: number, allow: boolean | null) => Promise<void>
      /** Take camera and microphone back from this guest's page, which reloads. */
      stopPreviewCapture?: (webContentsId: number) => Promise<void>
      /** "Open anyway": trust the certificate this guest's page just failed on, until the app quits. */
      acceptPreviewCertificate?: (webContentsId: number) => Promise<boolean>
      /** Run the page reader in one embedded frame of this window's preview guest. */
      readPreviewGuestFrame?: (
        webContentsId: number,
        steps: { at: number; of: number }[],
        code: string
      ) => Promise<null | { parts: unknown; site: string }>
      openExternal: (url: string) => Promise<void>
      onExternalOpenFailed?: (callback: (payload: ExternalOpenFailedPayload) => void) => () => void
      /** The free tier's browser challenge (electron/challenge-window.ts): load
       *  the account service's page in a hidden window, revealed only if the
       *  page asks for the human. Resolves with how the window ended. */
      freeTierChallenge?: {
        run: (request: {
          url: string
          required: boolean
          expiresIn?: number
          attempt?: number
        }) => Promise<ChallengeOutcome>
      }
      /** One-shot loopback callback listener for MCP OAuth against remote
       *  backends (electron/mcp-oauth-callback-ipc.ts): bind on THIS machine,
       *  pass redirectUri as client_redirect_uri to mcp.servers.oauth.start,
       *  await the provider redirect, relay code/state/iss via oauth.callback. */
      mcpOauth?: {
        listen: () => Promise<{ id: string; redirectUri: string }>
        wait: (
          id: string,
          timeoutMs?: number
        ) => Promise<{ code: null | string; error: null | string; iss: null | string; state: null | string }>
        cancel: (id: string) => Promise<boolean>
      }
      openPreviewInBrowser?: (url: string) => Promise<void>
      fetchLinkTitle: (url: string) => Promise<string>
      /** A site's icon as a data URL, or '' when it has none we can read.
       *  Resolved and cached in the main process (electron/favicon.ts). */
      resolveFavicon?: (url: string) => Promise<string>
      sanitizeWorkspaceCwd: (cwd?: null | string) => Promise<{ cwd: string; sanitized: boolean }>
      settings: {
        getDefaultProjectDir: () => Promise<{ defaultLabel: string; dir: null | string; resolvedCwd: string }>
        pickDefaultProjectDir: () => Promise<{ canceled: boolean; dir: null | string }>
        setDefaultProjectDir: (dir: null | string) => Promise<{ dir: null | string }>
      }
      preparedSubmissions?: {
        read: () => Promise<string>
        update: (key: string, entry: string | null) => Promise<void>
        /** Atomic in the main process: replace `key` only while it holds exactly `expected`
         *  (null = absent). `current` is the record stored afterwards. Group Send requires it. */
        compareAndSet?: (
          key: string,
          expected: string | null,
          entry: string | null
        ) => Promise<{ applied: boolean; current: string | null }>
      }
      zoom?: {
        get: () => Promise<{ level: number; percent: number }>
        /** Synchronous zoom factor of this window (1 = 100%). */
        factor?: () => number
        setPercent: (percent: number) => void
        onChanged: (callback: (payload: { level: number; percent: number }) => void) => () => void
      }
      /** Zoom of one Browser page (`webContentsId` of its `<webview>`), separate from the window's. */
      pageZoom?: {
        get: (webContentsId: number) => Promise<number>
        change: (webContentsId: number, action: 'zoom-in' | 'zoom-out' | 'zoom-reset') => void
        onChanged: (callback: (payload: { percent: number; webContentsId: number }) => void) => () => void
      }
      revealLogs: () => Promise<{ ok: boolean; path: string; error?: string }>
      /** One-shot: what Hermes recovered from since the renderer last asked (renderer reload, unclean last quit). */
      takeCrashRecoveryNotices?: () => Promise<
        Array<
          | { kind: 'renderer-recovered'; reason: string; at: number }
          | { kind: 'previous-run-unclean'; startedAt: number | null; version: string | null }
        >
      >
      getRecentLogs: () => Promise<{ path: string; lines: string[] }>
      /** Persist a renderer error-boundary catch to desktop.log (fire-and-forget). */
      reportRendererError?: (report: {
        label: string
        boundary: string
        message: string
        componentStack: string
      }) => void
      /** Append one raw line to desktop.log (fire-and-forget, notifyError path). */
      logLine?: (line: string) => void
      readDir: (path: string) => Promise<HermesReadDirResult>
      gitRoot?: (path: string) => Promise<string | null>
      // Reveal a path in the OS file manager (Finder / Explorer).
      revealPath?: (path: string) => Promise<boolean>
      // Open a DIRECTORY (created if missing) in the OS file manager.
      openDir?: (path: string) => Promise<{ ok: boolean; error?: string }>
      // Local Desktop runtime-plugin root (<HERMES_HOME>/desktop-plugins),
      // resolved by Electron independently of the connected backend (#66899).
      // Created on demand; returns the normalized absolute path.
      desktopPluginsRoot?: () => Promise<string>
      /** Refresh unified packages' desktop halves and return the touched paths. */
      reconcileDesktopPlugins?: () => Promise<string[]>
      /** The same refresh, also naming each package whose desktop half it refused and why. */
      reconcileDesktopPluginsReport?: () => Promise<{
        published: string[]
        refused: { name: string; profile?: string; reason: string }[]
      }>
      /** Make the app's copy of package `name` the desktop half from `profile`'s installed package. */
      adoptDesktopHalf?: (payload: { name: string; profile: string }) => Promise<{
        published: string[]
        refused: { name: string; profile?: string; reason: string }[]
      }>
      /** LOCAL `<HERMES_HOME>/logs` of `profile` (default: the active Desktop
       *  profile) — error card "Open Logs". */
      logsRoot?: (profile?: string) => Promise<string>
      // Local AGENT-plugin root (<HERMES_HOME>/plugins), same Electron-local
      // resolution. The disk door also scans it for `<name>/desktop/plugin.js`
      // so one agent-plugin package can ship a desktop UI half. Optional:
      // older Electron shells predate it — the scanner then skips this root.
      agentPluginsRoot?: () => Promise<string>
      // Rename a file/folder in place (new base name, same parent dir).
      renamePath?: (path: string, newName: string) => Promise<{ path: string }>
      // Write a small UTF-8 text file (hardened path, parent must exist).
      writeTextFile?: (path: string, content: string) => Promise<{ path: string }>
      // Move a file/folder to the OS trash (recoverable).
      trashPath?: (path: string) => Promise<boolean>
      /** The plugin SDK's folder-scoped file door (`ctx.files`). Main owns
       *  grants and checks every path; older shells lack it. */
      pluginFiles?: {
        request: (
          pluginId: string,
          labels: { buttonLabel: string; title: string }
        ) => Promise<HermesPluginFilesResult<{ folder: HermesPluginFolderGrant | null }>>
        grants: (pluginId: string) => Promise<HermesPluginFolderGrant[]>
        revoke: (pluginId: string, folderId?: string) => Promise<{ ok: true; removed: number }>
        op: (pluginId: string, request: Record<string, unknown>) => Promise<HermesPluginFilesResult>
        /** A grant was added or revoked in any window; returns an unsubscribe. */
        onChanged?: (callback: (change: { pluginId: string }) => void) => () => void
      }
      // Git-driven worktree management for the "Start work" flow.
      git?: {
        worktreeList: (repoPath: string) => Promise<HermesGitWorktree[]>
        worktreeAdd: (
          repoPath: string,
          options?: HermesWorktreeAddOptions
        ) => Promise<{ path: string; branch: string; repoRoot: string }>
        worktreeRemove: (
          repoPath: string,
          worktreePath: string,
          options?: { force?: boolean }
        ) => Promise<{ removed: string }>
        branchSwitch: (repoPath: string, branch: string) => Promise<{ branch: string }>
        // The local branches, plus the remote-tracking refs that have no local
        // branch, for the "convert a branch into a worktree" picker.
        branchList: (repoPath: string) => Promise<HermesGitBranch[]>
        // Local + remote-tracking branches for the "base branch" picker in the
        // new-worktree dialog. The remote default (origin/HEAD) is flagged so
        // the UI can preselect it.
        baseBranchList: (repoPath: string) => Promise<HermesGitBaseBranch[]>
        // Compact working-tree status for the composer coding rail. Null on a
        // non-repo / remote backend (where the Electron probe can't run).
        repoStatus: (repoPath: string) => Promise<HermesRepoStatus | null>
        // Working-tree-vs-HEAD unified diff for one file (the preview's diff
        // view). Empty string when the file is unchanged or not in a repo.
        fileDiff: (repoPath: string, filePath: string) => Promise<string>
        // Codex-style review pane: changed files per scope, per-file diff, and
        // stage / unstage / revert.
        review: {
          list: (repoPath: string, scope: HermesReviewScope, baseRef?: null | string) => Promise<HermesReviewList>
          diff: (
            repoPath: string,
            filePath: string,
            scope: HermesReviewScope,
            baseRef?: null | string,
            staged?: boolean
          ) => Promise<string>
          stage: (repoPath: string, filePath?: null | string) => Promise<{ ok: boolean }>
          unstage: (repoPath: string, filePath?: null | string) => Promise<{ ok: boolean }>
          revert: (repoPath: string, filePath?: null | string) => Promise<{ ok: boolean }>
          revParse: (repoPath: string, ref?: null | string) => Promise<null | string>
          commit: (repoPath: string, message: string, push: boolean) => Promise<{ ok: boolean }>
          // Diff (staged-or-all) + recent commit subjects for drafting a
          // commit message. Reads only; empty strings off-repo.
          commitContext: (repoPath: string) => Promise<{ diff: string; recent: string }>
          push: (repoPath: string) => Promise<{ ok: boolean }>
          shipInfo: (repoPath: string) => Promise<HermesReviewShipInfo>
          // The PR on each of the given branches — plus any known only by
          // number — for badging a list of sessions in one request instead of
          // one `pr view` per checkout.
          prList: (repoPath: string, branches: string[], numbers?: number[]) => Promise<HermesRepoPullRequests>
          createPr: (repoPath: string) => Promise<{ url: string }>
        }
        // Repo-first discovery: scan bounded roots for git repos (depth-capped).
        scanRepos: (
          roots: string[],
          options?: { maxDepth?: number; enabled?: boolean; excludePaths?: string[] }
        ) => Promise<{ root: string; label: string }[]>
      }
      userDevice?: UserDeviceBridge
      terminal: {
        attach: (id: string) => Promise<boolean>
        /** Best-effort current working directory of the live PTY child (POSIX
         *  only; null on Windows or when unavailable). Used to reopen a tab
         *  where the user last `cd`'d. */
        cwd: (id: string) => Promise<string | null>
        /** Explicit close: terminate the shell, including a disconnected attachment. */
        dispose: (id: string) => Promise<boolean>
        /** Browser cleanup releases the viewer without terminating its shell. */
        detach?: (id: string) => Promise<boolean>
        closeSaved?: (restoreKey: string) => Promise<boolean>
        onState?: (id: string, callback: (state: HermesTerminalState) => void) => () => void
        onData: (id: string, callback: (payload: string, options?: { replay: boolean }) => void) => () => void
        onExit: (id: string, callback: (payload: HermesTerminalExit) => void) => () => void
        resize: (id: string, size: { cols: number; rows: number }) => Promise<boolean>
        start: (options?: {
          cols?: number
          connectionId?: null | string
          cwd?: string
          profile?: string
          rows?: number
          restoreKey?: string
          resumeOnly?: boolean
        }) => Promise<HermesTerminalSession>
        write: (id: string, data: string) => Promise<boolean>
      }
      reachPreviewUrl?: (url: string, owner?: { connectionId: string; profile?: string }) => Promise<string>
      // Real-profile sign-ins for the in-app browser: main reads them from the backend host's real-profile
      // browser and sets them on the preview partition. Counts only, never a cookie.
      syncPreviewSignins?: (request: {
        connectionId?: null | string
        enabled: boolean
        profile?: null | string
      }) => Promise<PreviewSigninsResult>
      // P2-7: the per-profile imported-sign-ins record + cookie jar live in Electron main (userData),
      // so the renderer's local profile rename/delete flow signals main to move/clear them.
      migratePreviewSigninsForProfile?: (request: {
        oldProfile: string
        newProfile: string
      }) => Promise<{ ok: boolean }>
      dropPreviewSigninsForProfile?: (request: { profile: string }) => Promise<{ ok: boolean }>
      /** The saved gateway getConnection(profile) dials for this window, before it answers. */
      getConnectionTarget?: (profile?: null | string) => Promise<null | string>
      setActiveConnectionRoute?: (
        route: {
          connectionId?: null | string
          profile?: string
          registryScoped?: boolean
        } | null
      ) => void
      onClosePreviewRequested?: (callback: () => void) => () => void
      /** A page in the in-app Browser opened a new tab (electron/preview-guest-popups.ts). */
      onPreviewGuestOpenTab?: (callback: (request: { guestId: number; url: string }) => void) => () => void
      /** A page opened a popup; answering true brings it to the front. */
      onPreviewGuestPopup?: (inFront: (guestId: number) => boolean) => () => void
      onPreviewNav?: (callback: (command: 'back' | 'forward' | 'hard-reload' | 'reload') => boolean | void) => () => void
      onOpenFolderRequested?: (callback: () => void) => () => void
      onOpenUpdatesRequested?: (callback: () => void) => () => void
      onDeepLink?: (
        callback: (payload: { kind: string; name: string; params: Record<string, string> }) => void
      ) => () => void
      signalDeepLinkReady?: () => Promise<{ ok: boolean }>
      /** A pop-out's Sign in to Nous: the main window runs it. */
      requestCloudSignIn?: () => void
      /** The main window's half: whether a pop-out's sign-in request is queued (and take it). */
      takeCloudSignInRequest?: () => Promise<boolean>
      onCloudSignInRequested?: (callback: () => void) => () => void
      /** The main window's Cloud Nous sign-in succeeded: tell every window. */
      cloudSignInDone?: () => void
      /** Every window: the Cloud Nous sign-in succeeded (a parked Cloud machine redials). */
      onCloudSignedIn?: (callback: () => void) => () => void
      probePluginRepo?: (payload: {
        identifier?: string
        repo?: string
        /** A catalog pick's pin: the repository is read at that commit, not its default branch. */
        ref?: string
      }) => Promise<{
        ok: boolean
        agent: boolean
        desktop: boolean
        agentName?: string | null
        desktopName?: string | null
        warnings?: string[]
        insecure?: boolean
        /** The commit that was inspected; an install of this source is held to it. */
        sha?: string
        /** The agent manifest's `capabilities:` ids as written, `[]` when it declares none (Electron's probe);
         *  which of them the host supports is the host's disclosure (`capabilities`). Absent when unknown. */
        declaredCapabilities?: string[]
        /** The backend read the catalog entry at its pin (`inspectAgentPlugin`); never set by Electron's probe. */
        catalogPin?: boolean
        /** Inspection itself is missing here (not a failed read): Retry cannot help. */
        unavailable?: boolean
        error?: string
      }>
      installDesktopPlugin?: (payload: {
        identifier?: string
        repo?: string
        force?: boolean
        /** The commit the dialog reviewed; Electron installs exactly that tree or refuses. */
        sha?: string
        /** The catalog entry being installed: a standalone plugin records it so its card shows it installed. */
        catalogName?: string
      }) => Promise<{
        ok: boolean
        pluginName?: string
        path?: string
        error?: string
        /** The reviewed commit is gone from the source: the dialog reads it again. */
        sourceMoved?: boolean
        /** A plugin of that name is installed: Force replaces it. */
        exists?: boolean
      }>
      /** Move the app's copy of a plugin's page to the commit an agent on another machine has. Only a copy that
       *  follows this `follower` (or nobody yet) and came from the same repository moves; else `skipped`. */
      followDesktopHalf?: (payload: { package: string; source: string; sha: string; follower: string }) => Promise<{
        status: 'current' | 'failed' | 'skipped' | 'updated'
        error?: string
      }>
      /** Delete a STANDALONE desktop plugin folder (`<desktop-plugins root>/<name>`);
       *  Electron re-checks containment and refuses unified-package halves. */
      removeDesktopPlugin?: (payload: { name: string }) => Promise<{ ok: boolean; path?: string; error?: string }>
      onWindowStateChanged?: (callback: (payload: HermesWindowState) => void) => () => void
      onFocusSession?: (
        callback: (sessionId: string, owner?: { connectionId?: null | string; profile?: null | string }) => void
      ) => () => void
      onNotificationAction?: (callback: (payload: { actionId: string; sessionId?: string }) => void) => () => void
      /** Plugin (and other session-less) notification body/action activation. */
      onNotificationActivate?: (
        callback: (payload: { actionId?: string; activate?: string; notifyId?: string; tag?: string }) => void
      ) => () => void
      onPreviewFileChanged: (callback: (payload: HermesPreviewFileChanged) => void) => () => void
      onBackendExit: (callback: (payload: BackendExit) => void) => () => void
      // Soft gateway-mode apply: primary backend was torn down without a window
      // reload. Wipe session lists (skeletons) and re-dial.
      // `detail.profile`: only that profile's route moved (a plugin's setProfileBackend).
      // `detail.renamed`: another window renamed this agent; nothing else moved.
      onConnectionApplied?: (
        callback: (detail?: { profile?: string; renamed?: { connectionId: string; from: string; to: string } }) => void
      ) => () => void
      onPowerResume?: (callback: () => void) => () => void
      getOnBattery?: () => Promise<boolean>
      onBatteryChanged?: (callback: (onBattery: boolean) => void) => () => void
      /** Main's OS idle clock (`electron/presence.ts`); missing on an older preload. */
      presence?: {
        get: () => Promise<PresenceSnapshot>
        onChange: (callback: (snapshot: PresenceSnapshot) => void) => () => void
      }
      onBootProgress: (callback: (payload: DesktopBootProgress) => void) => () => void
      getBootstrapState: () => Promise<DesktopBootstrapState>
      /** Resolve This device without starting an install. Missing on an older preload. */
      probeLocalBackend?: () => Promise<{ bootstrapNeeded: boolean }>
      continueBootstrapLocal: () => Promise<{ ok: boolean }>
      recycleBackend?: (profile?: null | string) => Promise<{ ok: boolean }>
      resetBootstrap: () => Promise<{ ok: boolean }>
      // The blocked boot screen's actions (an earlier update still holds the install).
      updateHold: {
        recheck: () => Promise<{ ok: boolean }>
        quit: () => Promise<{ ok: boolean }>
        startAnyway: (request: { holdId: string; confirmed: true }) => Promise<{ ok: boolean }>
      }
      repairBootstrap: () => Promise<{ ok: boolean; error?: string }>
      cancelBootstrap: () => Promise<{ ok: boolean; cancelled: boolean }>
      onBootstrapEvent: (callback: (payload: DesktopBootstrapEvent) => void) => () => void
      getVersion: (scope?: { connectionId?: string; profile?: string }) => Promise<DesktopVersionInfo>
      getMachineProfile?: () => Promise<DesktopMachineProfile>
      /** The latest pm/venv/plugin-operation receipt (machine-readable):
       *  bisect disables, failed rebuilds, update-check results. null when
       *  no venv operation has run yet. */
      getSyncStatus: () => Promise<DesktopSyncReceipt | null>
      /** Restart the app in place — loads the swapped bundle when bundleSwapPending. */
      relaunchApp?: () => Promise<void>
      getRemoteDisplayReason?: () => Promise<string | null>
      updates: {
        check: (opts?: { force?: boolean }) => Promise<DesktopUpdateStatus>
        apply: (opts?: DesktopUpdateApplyOptions) => Promise<DesktopUpdateApplyResult>
        /** Persist this source install's update channel and return the fresh check. */
        setChannel?: (name: 'stable' | 'canary' | 'main') => Promise<DesktopUpdateStatus>
        getPrestage?: () => Promise<DesktopUpdatePrestagePreference>
        setPrestage?: (enabled: boolean) => Promise<DesktopUpdatePrestagePreference>
        onStatus?: (callback: (patch: DesktopUpdateStatusPatch) => void) => () => void
        onProgress: (callback: (payload: DesktopUpdateProgress) => void) => () => void
        /** Claim the pending packaged self-update run (null when none or already claimed). */
        takePendingRun?: () => Promise<UpdateRunReport | null>
        /** `sent` deletes the claimed record; false keeps it for the next attach. */
        ackPendingRun?: (sent: boolean) => Promise<void>
        onPendingRun?: (callback: () => void) => () => void
        /** Opt-in automatic update on the first launch after login (#123674). */
        auto?: {
          get: () => Promise<DesktopAutoUpdateView>
          set: (enabled: boolean) => Promise<DesktopAutoUpdateView>
          claim: () => Promise<DesktopAutoUpdateClaim>
          report: (report: DesktopAutoUpdateReport) => Promise<DesktopAutoUpdateView>
        }
      }
      desktopMetrics?: {
        /** Mirror this window's focused profile and its opt-in; false deletes that profile's pending crashes. */
        setEnabled?: (on: boolean, profile: string) => Promise<void>
        /** Claim this window's profile's pending renderer-crash reasons (null when off, none, or claimed). */
        takeRendererCrashes?: () => Promise<{ reasons: Array<'crash' | 'killed' | 'oom' | 'other'> } | null>
        /** `sent` drops the claimed reasons; false keeps them for the next attach. */
        ackRendererCrashes?: (sent: boolean) => Promise<void>
      }
      uninstall: {
        summary: () => Promise<DesktopUninstallSummary>
        run: (mode: DesktopUninstallMode) => Promise<DesktopUninstallResult>
        openAppsSettings: () => Promise<void>
      }
      themes: {
        // Download a VS Code Marketplace extension and return the raw color
        // theme files it contributes. The renderer converts + persists them.
        fetchMarketplace: (id: string) => Promise<DesktopMarketplaceThemeResult>
        // Search the Marketplace for color-theme extensions. An empty query
        // returns the most-installed themes.
        searchMarketplace: (query: string) => Promise<DesktopMarketplaceSearchItem[]>
      }
      // Find-in-page: delegates to Electron's webContents.findInPage on the
      // IPC sender's window so Cmd+F from a secondary session window
      // searches that window (not the primary). `onFoundInPage` returns the
      // unsubscribe fn; the renderer wires it via `initFindInPageListener`
      // in store/find-in-page.ts and tears it down when the FindBar unmounts.
      findInPage: (query: string, options?: { forward?: boolean; findNext?: boolean }) => Promise<{ count: number }>
      stopFindInPage: () => Promise<void>
      onFoundInPage: (callback: (result: { activeMatchOrdinal: number; count: number }) => void) => () => void
      // Main-process `before-input-event` forwards Ctrl/Cmd+F here so the
      // renderer can still open the FindBar when the OS compositor has
      // already grabbed the chord (#81727, e.g. Pop!_OS / GNOME).
      onOpenFindBarRequested?: (callback: () => void) => () => void
    }
  }
}

export interface HermesPluginFolderGrant {
  id: string
  name: string
  path: string
  grantedAt: string
}

export type HermesPluginFilesResult<T extends object = Record<string, unknown>> =
  | ({ ok: true } & T)
  | { ok: false; error: string; message: string }

export interface DesktopMarketplaceSearchItem {
  extensionId: string
  displayName: string
  publisher: string
  description: string
  installs: number
}

export interface DesktopMarketplaceThemeFile {
  label: string
  /** VS Code's `uiTheme` for this entry (vs-dark / vs / hc-black). */
  uiTheme?: string
  /** Raw theme JSON (JSONC) text, parsed + converted by the renderer. */
  contents: string
}

export interface DesktopMarketplaceThemeResult {
  extensionId: string
  displayName: string
  themes: DesktopMarketplaceThemeFile[]
}

export type HermesTerminalState = 'open' | 'reconnecting' | 'disconnected'

export interface HermesTerminalSession {
  /** Gateway the shell runs on (`local` = This device); Electron only. */
  connectionId?: null | string
  cwd: string
  id: string
  shell: string
  /** No shell was started: the tab's gateway was removed (`missing`), has no
   *  shell transport (`no-shell`), runs a Hermes that predates remote host
   *  terminals (`too-old`), uses a surface that disables them
   *  (`unsupported-surface`), or refused without saying which (`no-terminal`). */
  unavailable?: 'missing' | 'no-shell' | 'no-terminal' | 'too-old' | 'unresolved' | 'unsupported-surface'
  /** Server-owned process and replay; do not restore renderer scrollback. */
  persistent?: boolean
}

export interface HermesTerminalExit {
  code: number | null
  signal: string | null
}

export interface DesktopVersionInfo {
  /** Packaged client version, or the runtime version for source installs. */
  appVersion: string
  /** The active connection's backend runtime version ('' when unreachable). */
  backendVersion?: string
  /** This machine's install: the stamp for packages, `hermes --version` for source installs. */
  clientVersion?: string
  /** Fixed release identity. Commit builds have no update channel. */
  channel?: string | null
  electronVersion: string
  nodeVersion: string
  platform: string
  hermesRoot: string
  /** True when the running renderer bundle predates desktop changes in the
   *  installed source tree (runtime updated, app binary not rebuilt/swapped). */
  bundleOutOfSync?: boolean
  /** Commits under apps/desktop/ the running bundle is missing (null unknown). */
  bundleCommitsBehind?: null | number
  /** Build provenance from the install stamp (empty for packaged builds with
   *  no stamp / a bare `app.getVersion()` fallback). */
  baseVersion?: string
  branch?: string | null
  commit?: string | null
  distance?: number
  dirty?: boolean
  source?: 'build' | 'commit-build' | 'ci' | 'docker' | 'fallback' | 'git' | 'local' | 'nix' | 'unknown'
  distribution?: 'desktop-app' | 'docker' | 'nix'
  /** Who applies the next update (from the stamp). Names the Store on a
   *  Store-identity build — the Settings label keys off this, never
   *  process.windowsStore (which also matches sideloaded MSIX). */
  updateMechanism?: 'self' | 'app-installer' | 'electron-updater' | 'external' | 'microsoft-store'
  /** The artifact kind of the desktop app carrying this info ('bootstrap' |
   *  'bundled' | 'light'). 'bootstrap' is the old-style installer shell over
   *  a managed checkout; the Distribution label keys on it. */
  payload?: 'bootstrap' | 'bundled' | 'light'
  /** True when the runtime checkout carries the bootstrap installers'
   *  `.hermes-bootstrap-complete` receipt — install.sh / install.ps1 (or the
   *  desktop first-launch bootstrap) created it, a manual clone did not. */
  installedByScript?: boolean
  /** sha16 of the canonical install-root path — the per-install channel key and
   *  the shape `hermes update --install-id` prints. */
  installId?: string
  /** What this build carries (embedded / light / external) and where an
   *  external backend resolved from. Bundled artifacts run their payload; light
   *  artifacts have no runtime and only reach remote backends. */
  hermesRuntime?: { type: 'embedded' } | { type: 'light' } | { type: 'external'; source?: RuntimeSource }
  /** True when the bundle on disk is newer than the running process — a plain
   *  app restart (no rebuild, no installer) is enough to load it. */
  bundleSwapPending?: boolean
}

/** Where an external build's backend came from. Mirrors the resolution ladder
 *  in `resolveHermesBackend()`: `git` / `source` / sealed stewards are the
 *  Python install methods from `installation.tree.install_method()`; the
 *  Electron-only rungs (`hermes-root`, `path`, `system-python`, `bootstrap`)
 *  are resolution facts the backend cannot see. Each variant carries the
 *  location it resolved from, when there is one. */
export type RuntimeSource =
  | { type: 'hermes-root'; root: string } // HERMES_DESKTOP_HERMES_ROOT — explicit developer override
  | { type: 'git'; root: string } // checkout at a managed install root, $HERMES_HOME/hermes-agent
  | { type: 'source'; root: string } // a git checkout anywhere else
  | { type: 'docker'; root: string | null } // sealed tree stewarded by Docker
  | { type: 'nix'; root: string | null } // sealed tree stewarded by Nix
  | { type: 'desktop-app'; root: string | null } // sealed tree stewarded by the desktop bundle
  | { type: 'desktop-bootstrap'; root: string } // canonical install created by the desktop first-launch bootstrap
  | { type: 'unknown' } // no stamp, no .git — provenance cannot be told
  | { type: 'path'; command: string } // an existing `hermes` CLI found on PATH
  | { type: 'system-python'; command: string } // pip-installed hermes_cli on system Python
  | { type: 'bootstrap' } // nothing usable yet; the first-launch installer runs

export type DesktopUninstallMode = 'full' | 'gui' | 'lite'

export interface DesktopUninstallSummary {
  /** Local package ownership, resolved by Electron before offering removal. */
  code_removal_allowed: boolean
  /** Native removal steps when the OS or a package manager owns removal. */
  native_removal_instructions: null | string
  hermes_home: string
  agent_installed: boolean
  gui_installed: boolean
  source_built_artifacts: string[]
  packaged_app_paths: string[]
  userdata_dir: string
  userdata_exists: boolean
  platform: string
  running_app_path?: null | string
  probe?: string
}

export interface DesktopUninstallResult {
  ok: boolean
  mode?: DesktopUninstallMode
  willRemoveAppBundle?: boolean
  scriptPath?: string
  error?: string
  message?: string
}

export interface DesktopUpdateCommit {
  sha: string
  summary: string
  author: string
  at: number
}

export type UpdaterMechanismClient =
  | 'app-installer'
  | 'electron-updater'
  | 'external'
  | 'microsoft-store'
  | 'windows-handoff'
  | 'posix-handoff'
  | 'manual'

export type DesktopUpdatePrestageState = 'idle' | 'staging' | 'ready' | 'failed'

export interface DesktopUpdatePrestagePreference {
  enabled: boolean
  supported: boolean
}

export interface DesktopUpdateStatusPatch {
  preparedVersion?: string
  prestageStatus: DesktopUpdatePrestageState
  prestageSupported: boolean
}

export interface DesktopUpdateStatus {
  supported: boolean
  retirement?: {
    state: 'discontinued'
    destination: string
    version: string
    message?: string
  }
  /** Which mechanism owns updates for this install (see electron/updater). */
  mechanism?: UpdaterMechanismClient
  updateAvailable?: boolean
  /** Version already downloaded/staged in the background and ready for immediate restart. */
  preparedVersion?: string
  /** Current background pre-stage lifecycle state for packaged updates. */
  prestageStatus?: DesktopUpdatePrestageState
  /** True when this install supports background pre-download/pre-stage. */
  prestageSupported?: boolean
  branch?: string
  currentBranch?: string
  reason?: string
  message?: string
  error?: string
  /** Exact commits behind. null = update available, but the count is
   *  unknowable (shallow clone without a merge-base) — never render it as a
   *  literal number. */
  behind?: number | null
  currentSha?: string
  /** Backend only: the version string the backend reports for itself. */
  currentVersion?: string
  /** The R2 channel name; independent of source branch and package version. */
  channel?: string
  /** The install's source_check can persist a channel (older runtimes cannot). */
  channelSelectable?: boolean
  /** The latest release tag on a release-feed channel, e.g. `v0.18.0`. */
  latestTag?: string | null
  /** GitHub release tag for patch-notes lookup when distinct from native latestTag (e.g. MSIX quad or vX.Y.Z+canary.*). */
  releaseTag?: string | null
  /** Source stable: the release version the channel resolves to, e.g. `0.21.6`. */
  sourceVersion?: string
  /** Source stable: true when forward-only and proven newer than the release; null when forward-only
   *  kept this build without proof (shallow history, compare unreachable); absent from older checkers. */
  aheadOfRelease?: boolean | null
  /** Source stable: the checkout already contains the release, so installing it moves back. */
  rollback?: boolean
  /** Source stable: `hermes update` would refuse the release (it predates the gateway runtime these
   *  session stores use), so it is held instead of offered. */
  held?: 'downgrade'
  targetSha?: string
  commits?: DesktopUpdateCommit[]
  dirty?: boolean
  fetchedAt?: number
}

export type DesktopUpdateDirtyStrategy = 'abort' | 'stash' | 'force'

export interface DesktopUpdateApplyOptions {
  dirtyStrategy?: DesktopUpdateDirtyStrategy
  /** The user has seen the running work an `active-work` refusal named, and installs anyway. */
  confirmActiveWork?: boolean
  /** The user chose to stop that work instead of waiting for it. */
  stopActiveWork?: boolean
}

export type DesktopAutoUpdateOutcome =
  | 'handed-off'
  | 'updated'
  | 'up-to-date'
  | 'failed'
  | 'skipped-dirty'
  | 'skipped-unsupported'
  | 'skipped-busy'
  | 'skipped-unreleased-branch'
  | 'check-failed'
  | 'deferred-timeout'

export interface DesktopAutoUpdateAttempt {
  sessionKey: string
  at: number
  outcome: DesktopAutoUpdateOutcome
  target?: string
  message?: string
}

export interface DesktopAutoUpdateView {
  enabled: boolean
  supported: boolean
  /** `login` = key changes on logout/login; `boot` = only on reboot (Linux without logind, fallbacks). */
  sessionScope: 'login' | 'boot'
  lastAttempt: DesktopAutoUpdateAttempt | null
}

export interface DesktopAutoUpdateClaim {
  action: 'run' | 'skip' | 'defer'
  reason: string
  sessionKey: string
  retryInMs?: number
  activeAgents?: number
}

export interface DesktopAutoUpdateReport {
  sessionKey: string
  outcome: DesktopAutoUpdateOutcome
  target?: string
  message?: string
}

export interface DesktopUpdateApplyResult {
  ok: boolean
  /** With error `active-work`: what this machine is running, which would keep Hermes closed. */
  activeWork?: UpdateActiveWorkUnit[]
  /** macOS/Linux source installs: whether the update can stop that work instead of waiting for it. */
  canStopActiveWork?: boolean
  /** False when the apply-time check found nothing to install. */
  updateAvailable?: boolean
  branch?: string
  error?: string
  message?: string

  /** True when no staged updater exists (CLI install) and the user should run
   *  `hermes update` themselves. `command` is the exact line to run. */
  manual?: boolean
  command?: string
  hermesRoot?: string
  /** True when the backend was updated but the GUI couldn't be relaunched in
   *  place (AppImage / dev run): the new version loads on next launch. */
  backendUpdated?: boolean
  /** False when the running GUI package was NOT replaced by this update
   *  (Linux GUI/backend skew, or a sandbox-blocked relaunch). Distinguishes
   *  "backend only" outcomes from a real in-place GUI relaunch. (#45205) */
  guiUpdated?: boolean
  /** True for the Linux GUI/backend-skew terminal state: backend updated but
   *  the running AppImage/.deb/.rpm shell is unchanged and must be
   *  reinstalled. Renders a closeable "update the desktop app" message. */
  guiSkew?: boolean
  /** True when the update finished but the app must be quit + reopened by hand
   *  (e.g. the rebuilt sandbox helper isn't launchable): keep a working
   *  window, don't auto-quit into a dead app. (#45205) */
  manualRestart?: boolean
  /** True when the auto-relaunch was skipped specifically because the rebuilt
   *  chrome-sandbox helper is not launchable (not root:root + setuid). */
  sandboxBlocked?: boolean
  /** True when a detached relauncher took over (macOS bundle swap / Linux
   *  re-exec): the app is about to quit and reopen itself. */
  handedOff?: boolean
}

export type DesktopUpdateStage =
  | 'idle'
  | 'prepare'
  | 'fetch'
  | 'pull'
  | 'pydeps'
  | 'update'
  | 'rebuild'
  | 'restart'
  | 'done'
  | 'manual'
  /** Backend updated but the running GUI package (AppImage/.deb/.rpm) was NOT
   *  changed — the user must update/reinstall the desktop app. Terminal,
   *  closeable; never claims the GUI was updated. (#45205) */
  | 'guiSkew'
  /** Work that began during the download stopped the install. Nothing changed; the window that
   *  started it asks the user. */
  | 'activeWork'
  | 'error'

export interface DesktopUpdateProgress {
  stage: DesktopUpdateStage
  message: string
  percent: number | null
  error: string | null
  at: number
}

export interface DesktopPluginProfileRoute {
  // Registry source identity. Pair with profile; profile names are not unique
  // across sources.
  connectionId: string
  mode: 'local' | 'remote'
  // Electron's authoritative registry primary. Absent on older shells.
  primary?: true
  profile: string
  targetProfile: string
}

export interface PreviewSigninsResult {
  status: 'cleared' | 'disabled' | 'error' | 'imported' | 'remote'
  imported: number
  skipped: number
  failed: number
  cleared: number
  error?: string
}

export interface HermesConnection {
  baseUrl: string
  customWindowControls?: boolean
  darwinMajor?: number
  isFullscreen: boolean
  isMaximized?: boolean
  // The live, RESOLVED connection mode. Only ever 'local' or 'remote' — a
  // 'cloud' saved-config entry resolves to a 'remote' connection under the hood
  // (cloud-auto-discovery Q3/Q6), so this never carries 'cloud'.
  mode?: 'local' | 'remote'
  // 'native': this machine's gateway; no static token, per-call private grants.
  authMode?: 'native' | 'oauth' | 'token'
  remoteHost?: string
  remoteIdentity?: string
  remoteKind?: 'cloud' | 'ssh' | 'url'
  remoteHermesVersion?: string
  // An SSH connection's configured destination; `port` is absent for 22, and
  // `remoteProfile` is the one remote agent it is pinned to, if any.
  ssh?: { port?: null | number; remoteProfile?: null | string }
  nativeChrome?: { start: number; top: number; end: number }
  nativeOverlayWidth: number
  // 'profile': the profile's own saved override, which wins over the window's saved connection.
  source?: 'env' | 'local' | 'profile' | 'registry' | 'settings'
  token: string
  wsUrl: string
  logs: string[]
  // Set for pool (non-primary) backends so the renderer knows which profile a
  // connection belongs to.
  profile?: string
  // The registry connection this descriptor resolves to. Registry-scoped
  // secondaries carry it directly; legacy primary remotes preserve it from
  // their selected stored route before dialing.
  connectionId?: string
  deviceTarget?: DialedGateway // Light only
  // A desktop plugin runs this profile's backend on this computer
  // (host.setProfileBackend). It lists this host's profiles, not its own.
  launcher?: { plugin: string }
  // True only when getConnectionFor explicitly resolved a v2 registry route.
  // An inferred connectionId identifies the visible source but its v1 profile
  // name may still be a client-side routing alias rather than a backend profile.
  registryScoped?: boolean
  // True only when `profile` is a request scope on the shared primary backend.
  // A pooled backend also carries `profile`, so presence alone cannot identify
  // the shared-primary routing case.
  sharedPrimary?: boolean
  // True when `profile` is a request scope on a SHARED registry remote/cloud
  // backend (one host, many profiles) — the registry analogue of sharedPrimary.
  sharedRemote?: boolean
  windowButtonPosition: { x: number; y: number } | null
}

export interface HermesTitleBarTheme {
  background: string
  foreground: string
}

/** Turns in flight, so the main process can confirm before a quit kills them. */
export interface HermesActiveWork {
  count: number
  titles: string[]
  /** Speech output still consumes the frame-published transcript while streaming. */
  voiceActive?: boolean
  /** File names with unsaved Files-pane edits; the main process asks before discarding them. */
  unsavedFiles?: string[]
}

export interface HermesWindowState {
  customWindowControls?: boolean
  darwinMajor?: number
  isFullscreen: boolean
  isMaximized?: boolean
  isMinimized?: boolean
  isVisible?: boolean
  nativeChrome?: { start: number; top: number; end: number }
  nativeOverlayWidth: number
  windowButtonPosition: { x: number; y: number } | null
}

export interface DesktopProfileRoute {
  connectionId: null | string
  profile: string
}

/** Why the saved default route changed: a user chose it, or a profile rename/delete rewrote it. */
export type DesktopDefaultProfileChange = 'chosen' | 'removed' | 'renamed'

export interface DesktopActiveProfile {
  // The desktop's stored profile preference, or null when unset (legacy launch
  // that defers to the sticky active_profile / default).
  profile: string | null
}

export interface DesktopConnectionConfig {
  envOverride: boolean
  // The saved connection mode. 'cloud' is a Hermes Cloud connection: it carries
  // a remote-shaped block (remoteUrl = the selected agent's dashboardUrl,
  // remoteAuthMode 'oauth') but is remembered as cloud so settings reopens into
  // the cloud picker. Resolution treats cloud exactly as remote
  // (cloud-auto-discovery Q3/Q6).
  mode: 'local' | 'remote' | 'cloud' | 'ssh'
  // The profile this config describes, or null for the global/default
  // connection. Per-profile entries let a profile point at its own backend.
  profile: null | string
  remoteAuthMode: 'oauth' | 'token'
  remoteOauthConnected: boolean
  remoteTokenPreview: string | null
  remoteTokenSet: boolean
  // Whether OS-keychain-backed encryption (Electron safeStorage) is currently
  // available on this machine. When false, a persisted remote token can only be
  // stored as plain text on disk (with an explicit opt-in).
  secureTokenStorage: boolean
  // Whether the currently-persisted remote token is stored with encoding
  // 'plain' AND this machine cannot secure it (plain text on disk in
  // connection.json on a keyring-less machine). Stays false while keychain
  // encryption is opted out — plain text is the chosen mode there.
  remoteTokenPlainText: boolean
  remoteUrl: string
  // For a 'cloud' connection: the persisted Hermes Cloud org (slug or id) the
  // connected instance was discovered under, so Settings → Gateway can reopen
  // into that org. Empty string for remote/local.
  cloudOrg: string
  sshHost: string
  sshUser: string
  sshPort: number | null
  sshKeyPath: string
  sshRemoteHermesPath: string
  sshRemoteProfile: string
  // Per-profile scope only: the plugin that runs this profile's backend, or null.
  launcher?: null | { plugin: string }
}

export interface DesktopProfileBackendTarget {
  /** The plugin that runs the profile's backend; the confirm names it. */
  plugin: string
  profile: string
  /** The plugin's own one-line reason, shown in the confirm as its words. */
  purpose?: string
}

export interface DesktopProfileBackendConfirm {
  confirmed: boolean
  /** One-time: stands for this answer in the set or clear that follows. */
  grant?: string
}

export interface DesktopProfileBackendInput extends DesktopProfileBackendTarget {
  grant?: string
  token: string
  /** A loopback base URL (http://127.0.0.1:<port>). */
  url: string
}

export interface DesktopConnectionConfigInput {
  mode: 'local' | 'remote' | 'cloud' | 'ssh'
  // When set, the save/apply/test targets this profile's per-profile remote
  // override instead of the global connection.
  profile?: null | string
  remoteAuthMode?: 'oauth' | 'token'
  remoteToken?: string
  // When true and secure (OS-keychain) storage is unavailable, persist the
  // remote token as plain text on disk instead of failing. Requires an explicit
  // user opt-in from the renderer.
  allowPlainTextToken?: boolean
  remoteUrl?: string
  // For a 'cloud' connection: the selected Hermes Cloud org (slug or id) to
  // persist so Settings can reopen into it. Ignored for remote/local modes.
  cloudOrg?: string
  cloudName?: string
  sshHost?: string
  sshUser?: string
  sshPort?: number | null
  sshKeyPath?: string
  sshRemoteHermesPath?: string
  sshRemoteProfile?: string
  // For a URL-remote/cloud per-profile override: the profile name on the remote
  // host when it differs from this Desktop routing label.
  remoteProfile?: string
}

export interface DesktopConnectionTestResult {
  baseUrl?: string
  ok?: boolean
  version?: string | null
  reachable?: boolean
  sshError?:
    | 'auth-failed'
    | 'hermes-not-found'
    | 'host-key-changed'
    | 'interactive-auth'
    | 'timeout'
    | 'unreachable'
    | 'unsupported-platform'
    | 'update-required'
    | 'unknown'
    | null
  error?: string | null
  host?: string
  remoteHermesPath?: string
  remoteHermesVersion?: string
  remotePlatform?: string
}

// ── v2 multi-connection registry (named agent sources) ─────────────────────

export type DesktopConnectionKind = 'cloud' | 'local' | 'remote' | 'ssh'

// A registered agent source as the renderer sees it: token bytes never cross
// the IPC boundary (preview + set flag instead, like DesktopConnectionConfig).
export interface DesktopRegistryConnection {
  id: string
  kind: DesktopConnectionKind
  // Required, registry-unique device name ("Homelab", "Work laptop").
  label: string
  url?: string
  authMode?: 'oauth' | 'token'
  org?: string
  host?: string
  user?: string
  port?: number
  keyPath?: string
  remoteHermesPath?: string
  remoteProfile?: string
  agentExec?: boolean
  description?: string
  /** An SSH machine saved for agent tools that has no Hermes: never an agent machine. Derived by the
   *  registry's owner from its last probe; never sent back in a save. */
  agentToolsOnly?: boolean
  tokenSet: boolean
  tokenPreview: null | string
  // Names of the stored extra gateway headers (Cloudflare Access etc.);
  // header VALUES are secrets and never cross the IPC boundary. Optional so
  // fixtures/older payloads without the field remain valid.
  headerNames?: string[]
  // Last-known stable backend identity (the /api/status `install_id`).
  // Present once a roster enumeration or connection test has seen it; two
  // connections sharing it are one physical backend registered under two
  // addresses (display-only "Same backend as …" hint in Settings).
  installId?: string
  // Hermes Cloud machine sync: the account (`${userId}:${orgId}`, CloudAccount.id) and the
  // portal machine this row stands for, and whether the sync saved it (vs adopted a row the
  // user saved by hand). See electron/cloud-machines-types.ts.
  cloudAccountId?: string
  cloudMachineId?: string
  portalAgentId?: string
  autoDiscovered?: boolean
}

export interface DesktopConnectionsRegistry {
  version: number
  // id of the connection that owns the window/primary backend.
  primary: string
  // Preserve old installs by defaulting to the explicit primary; users may
  // instead resume the last successfully opened source.
  launchMode?: 'last-used' | 'primary'
  // Last source the Sessions workspace opened successfully. Optional for
  // compatibility with an older Electron main during a rolling app update.
  lastUsed?: string
  // Whether OS-keychain-backed encryption (Electron safeStorage) is available;
  // false drives the plain-text token opt-in on keyring-less Linux.
  secureTokenStorage: boolean
  connections: DesktopRegistryConnection[]
}

export interface DesktopRegistryConnectionInput {
  // Present for edits; omitted on create (the main process mints the id).
  id?: string
  kind: DesktopConnectionKind
  label: string
  url?: string
  authMode?: 'oauth' | 'token'
  // Plaintext token to store (encrypted at rest); omit to keep the saved one.
  token?: string
  allowPlainTextToken?: boolean
  // Extra gateway headers for remote/cloud entries (access proxies such as
  // Cloudflare Access). The map is authoritative when present: name → new
  // plaintext value (encrypted at rest), or null to keep the stored secret
  // for that name. Omit the field entirely to keep the saved set unchanged.
  headers?: Record<string, null | string>
  org?: string
  host?: string
  user?: string
  port?: null | number
  keyPath?: string
  remoteHermesPath?: string
  remoteProfile?: string
  agentExec?: boolean
  description?: string
}

// One agent in the union roster: a profile on a registered source, with the
// pre-computed @name-device handle for duplicate profile names.
export interface DesktopRosterAgent {
  connectionId: string
  connectionKind: DesktopConnectionKind
  connectionLabel: string
  profile: string
  targetProfile?: string
  handle: string
  /** Credential-free `/api/profiles` fields Electron and Webapp enumerate for this row.
   *  The only source of another machine's title, display name, description, avatar flag,
   *  and Bot Mode ui_meta before a direct socket read — the renderer's own profile list
   *  answers for the active gateway alone. */
  profileMetadata?: {
    description?: string
    display_name?: string
    has_avatar?: boolean
    title?: string
    ui_meta?: Record<string, unknown>
  }
  // False when this source lists the profile but does not serve it.
  // Absent means the source's own reachable flag.
  reachable?: boolean
}

export interface DesktopAgentRoster {
  agents: DesktopRosterAgent[]
  /** Registry source whose agents are already represented by the active
   * gateway's rich profiles.list rows; mergers annotate instead of duplicate. */
  primaryConnectionId?: string
  sources: {
    connectionId: string
    label: string
    kind: DesktopConnectionKind
    reachable: boolean
    error?: string
    needsSignIn?: boolean
    // Stable backend identity (/api/status install_id) when known.
    installId?: string
  }[]
}

// Per-connection result row from the update fan-out.
export interface DesktopConnectionUpdateResult {
  connectionId: string
  label: string
  kind: DesktopConnectionKind
  ok: boolean
  skipped?: boolean
  reason?: string
  detail?: string
  error?: string
  /** With reason `active-work`: what this device is running. */
  activeWork?: UpdateActiveWorkUnit[]
  canStopActiveWork?: boolean
}

/** Why Desktop will not update a machine itself (an SSH host gateway it attached to, or a macOS
 *  drain it cannot prove), reported before any update click. */
export interface DesktopMachineUpdateBlocker {
  reason: string
  message: string
}

export type DesktopManagedConnectionUpdateOutcome =
  | 'updated'
  | 'update-failed'
  | 'restore-failed'
  | 'update-and-restore-failed'
  | 'refused'

export interface DesktopManagedUpdateReceipt {
  correlationId: string
  // Additive receipt outcomes remain forward-compatible with newer updater
  // kernels instead of making an older renderer reject their proof.
  outcome: string
  startedAt?: string
  finishedAt?: string
  preSha?: string
  postSha?: string
  preVersion?: string
  postVersion?: string
  stopReason?: string
  followups?: Array<{ step: string; reason: string }>
  userAction?: { step: string; reason: string } | null
}

export interface DesktopManagedConnectionUpdateResult {
  connectionId: string
  correlationId: string
  ok: boolean
  updateOk: boolean
  restoreOk: boolean
  outcome: DesktopManagedConnectionUpdateOutcome
  exitCode: number | null
  receipt: DesktopManagedUpdateReceipt | null
  scopes: Array<{ profile: string; restored: boolean; error?: string }>
  /** Post-commit steps a successful update still owes (named in `message`). */
  owed?: Array<{ step: string; reason: string }>
  error?: string
  message?: string
}

export interface DesktopSshResolveResult {
  hostname: string | null
  identityFile: string | null
  port: number | null
  user: string | null
}

export interface DesktopSshHostsResult {
  hosts: string[]
}

export interface DesktopAuthProvider {
  name: string
  displayName: string
  // True when this provider authenticates with a username + password
  // (the gateway's /login page renders a credential form) rather than an
  // OAuth redirect. The session/cookie/ws-ticket machinery is identical;
  // only the login-page form and the desktop's button copy differ.
  supportsPassword?: boolean
}

export interface DesktopConnectionProbeResult {
  baseUrl: string
  reachable: boolean
  authMode: 'oauth' | 'token' | 'unknown'
  /** The gateway takes a session token, even when `authMode` is `oauth`. */
  acceptsSessionToken: boolean
  providers: DesktopAuthProvider[]
  version: string | null
  error: string | null
}

export interface ExternalOpenFailedPayload {
  url: string
  message?: string
  /** Machine-readable failure class; the dialog picks localized copy per code. */
  code?: 'missing-file'
}

export interface DesktopOauthLoginOptions {
  /**
   * Registry-draft identity for a sign-in that runs before the draft is
   * saved. The main process derives the login window's cookie partition from
   * the settled connection id; without it an unsaved draft's session lands in
   * the legacy shared jar the saved connection never reads.
   */
  connectionId?: null | string
  /** Draft label — used to mint the id when `connectionId` is absent. */
  label?: string
  /**
   * Draft entry kind — the kind the save will persist. Together with
   * `authMode` it gates the pre-save cookie jar: only a cookie-auth remote
   * draft gets its own jar; cloud and token drafts sign in on the legacy
   * shared jar, which is what they read after the save.
   */
  kind?: DesktopConnectionKind
  /** Draft auth mode ('oauth' | 'token') the save will persist. */
  authMode?: 'oauth' | 'token'
  /** The gateway refused the saved session: only a new one counts as signed in, and it stays until then. */
  renew?: boolean
}

export interface DesktopOauthLoginResult {
  ok: boolean
  baseUrl?: string
  connected: boolean
  // The user backed out in the browser (Deny): not signed in, not an error.
  cancelled?: boolean
  error?: string
  /**
   * The connection id the session was written for. A pre-save sign-in should
   * pin this into the draft so the later save reuses the same id (and jar).
   */
  connectionId?: string
}

export interface DesktopOauthLogoutResult {
  remoteConfirmed?: boolean
  replaced?: boolean
  ok: boolean
  connected: boolean
}

// --- Hermes Cloud ---

export interface DesktopCloudStatus {
  // The portal base URL the desktop talks to (default or env-overridden).
  portalBaseUrl: string
  // Whether the desktop holds a live portal session (refresh token or an
  // unexpired access token). Discovery validates it with the portal.
  signedIn: boolean
}

// A discovered Hermes Cloud agent — the trimmed DTO from NAS GET /api/agents.
export interface DesktopCloudAgent {
  id: string
  name: string
  status: string
  // null until the agent has a provisioned dashboard (show "provisioning…").
  dashboardUrl: string | null
  // "active" | "degraded" | "down" | "unknown".
  dashboardGatewayState: string
}

// The org the desktop session is pinned to (chosen in the browser at sign-in).
export interface DesktopCloudOrg {
  id: string
  slug: string | null
  name: string
  isPersonal: boolean
  // "OWNER" | "MEMBER".
  role: string
}

// Discovery result: the agent list, plus the org it was scoped to (echoed by
// the portal, else the session's `org_id`) so the desktop persists it.
// Desktop's portal token is pinned to one team, so it never asks for one; the
// Webapp's serving gateway signs in with its own portal account and may (409).
export type DesktopCloudDiscoverResult =
  | { agents: DesktopCloudAgent[]; org?: DesktopCloudOrg | null; needsOrgSelection?: false }
  | { needsOrgSelection: true; orgs: DesktopCloudOrg[] }

export interface DesktopCloudAgentSignInResult {
  // The agent gateway base URL the silent sign-in targeted.
  baseUrl: string
  // Whether an agent bearer was minted and stored for this gateway.
  connected: boolean
  // The saved connection the sign-in authenticated, when the sign-in itself saved one (Webapp).
  connectionId?: string
}

export interface DesktopBootProgress {
  error: string | null
  /** The kind of the error main reported, when it has one the overlay reads (an SSH gateway attach failure). */
  errorKind?: string | null
  fakeMode: boolean
  /** True when the boot failure is a Nous Cloud agent that is down (HTTP 502/503/504). */
  isCloudBackendDown?: boolean
  message: string
  phase: string
  progress: number
  /**
   * True when the boot failure carried by `error` was a TRANSIENT remote
   * failure (dropped SSH/HTTP registered connection, mint timeout) that the
   * renderer may retry automatically. Absent/false on success updates,
   * local failures, and confirmed reauth rejections.
   */
  retryable?: boolean
  running: boolean
  /** Structured HTTP status when the boot failure carried one (e.g. 503). */
  statusCode?: number | null
  timestamp: number
  /** Set while an earlier update's hold keeps the local backend from starting (blocked boot screen). */
  updateHold?: UpdateHoldWire | null
}

/** What holds the install while the boot is blocked: one definition, shared with the main process. */
export type { GatewayServiceBridge, GatewayServiceStatus } from '../electron/gateway-service-types'
export type { UpdateHoldWire } from '../electron/update-hold-types'

// First-launch install ("bootstrap") event types -- emitted by
// electron/bootstrap-runner.ts and observed by the renderer install overlay.
// Mirrors the event shapes emitted by runBootstrap()'s onEvent callback.

export interface DesktopBootstrapStageDescriptor {
  name: string
  title?: string
  category?: string
  needs_user_input?: boolean
}

export type DesktopBootstrapStageState = 'pending' | 'running' | 'succeeded' | 'skipped' | 'failed'

export interface DesktopBootstrapStageResult {
  state: DesktopBootstrapStageState
  durationMs: number | null
  startedAt: number | null
  json: { ok: boolean; skipped?: boolean; reason?: string | null; stage: string } | null
  error: string | null
}

export interface DesktopBootstrapUnsupportedPlatform {
  platform: string
  activeRoot: string
  installCommand: string
  docsUrl: string
}

export interface DesktopBootstrapSetupChoice {
  platform: string
  activeRoot: string
  /** What the local card represents: 'none' = installer offer; the rest = use existing. */
  local: 'none' | 'installed' | 'bundled'
  /** This artifact is a bundled install (payload ships in-app). */
  bundled: boolean
}

export interface DesktopBootstrapState {
  active: boolean
  manifest: { type: 'manifest'; stages: DesktopBootstrapStageDescriptor[]; protocolVersion: number | null } | null
  stages: Record<string, DesktopBootstrapStageResult>
  error: string | null
  log: Array<{ ts: number; stage: string | null; line: string; stream?: 'stdout' | 'stderr' }>
  startedAt: number | null
  completedAt: number | null
  setupChoice: DesktopBootstrapSetupChoice | null
  unsupportedPlatform: DesktopBootstrapUnsupportedPlatform | null
  /** This artifact is a bundled install (payload ships in-app). */
  bundled: boolean
}

export type DesktopBootstrapEvent =
  | { type: 'dismissed' }
  | {
      type: 'setup-choice'
      active: boolean
      platform?: string
      activeRoot?: string
      local?: DesktopBootstrapSetupChoice['local']
      bundled?: boolean
    }
  | { type: 'manifest'; stages: DesktopBootstrapStageDescriptor[]; protocolVersion: number | null }
  | {
      type: 'stage'
      name: string
      state: DesktopBootstrapStageState
      durationMs?: number
      json?: DesktopBootstrapStageResult['json']
      error?: string | null
    }
  | { type: 'log'; stage?: string | null; line: string; stream?: 'stdout' | 'stderr' }
  | { type: 'complete'; marker: Record<string, unknown> }
  | { type: 'failed'; stage?: string | null; error: string }
  | {
      type: 'unsupported-platform'
      platform: string
      activeRoot: string
      installCommand: string
      docsUrl: string
    }

export interface HermesApiRequest {
  /** Transfer-only pin checked against the resolved registry backend on each send. */
  expectedTransferUrl?: string
  /** Transfer-only pin for an SSH source, checked against its saved row on each send. */
  expectedTransferSource?: string
  path: string
  method?: string
  body?: unknown
  // Single-file multipart upload (FastAPI UploadFile endpoints). Mutually
  // exclusive with `body`; bytes transfer over IPC as a structured-clone
  // ArrayBuffer. Token-mode backends only.
  upload?: { filename: string; contentType?: string; bytes: ArrayBuffer }
  timeoutMs?: number
  // Route this REST call to a specific profile's backend. Omit for the primary
  // (window) backend. Read-only cross-profile data is served by the primary, so
  // this is only needed for profile-scoped live/settings calls.
  profile?: string | null
  // Route this REST call to a specific REGISTERED gateway connection (v2
  // registry). Data owned by a remote gateway — cron jobs and their run
  // sessions — lives in that host's state.db, so requests for it must resolve
  // through the owning connection, not the local profile pool. Omit / '' to
  // keep the legacy profile-routed path; explicit 'local' forces this device.
  connectionId?: string | null
  // Passive background read that must never cold-start a pooled backend (#103375).
  // When true and the target profile has no warm pool entry, the main process
  // fails fast without spawning a child or consuming a pool slot, so background
  // tile reconciles cannot starve interactive opens.
  passive?: boolean
  // An interactive Settings scope selection may cold-start a profile backend.
  // Keep that intent separate from passive hydration so the pool can reserve a
  // slot for the user's visible request.
  priority?: 'foreground'
}

export interface HermesLocalFileUploadRequest extends Pick<HermesApiRequest, 'connectionId' | 'passive' | 'profile'> {
  filePath: string
  filename: string
  path: '/api/chat/image-upload' | '/api/chat/media-upload'
}

export interface HermesPreviewTarget {
  binary?: boolean
  byteSize?: number
  kind: 'file' | 'url'
  label: string
  large?: boolean
  language?: string
  mimeType?: string
  path?: string
  previewKind?: 'binary' | 'directory' | 'html' | 'image' | 'missing' | 'pdf' | 'text'
  renderMode?: 'preview' | 'source'
  source: string
  url: string
}

export interface HermesReadFileTextResult {
  binary?: boolean
  byteSize?: number
  /** The gateway's write-text can write text as sent (`exact`). Missing on gateways that write in text mode. */
  exactWrites?: boolean
  language?: string
  mimeType?: string
  path: string
  text: string
  truncated?: boolean
}

/** Structured failure for a preview read. The main process returns this (it
 *  does NOT reject the IPC call) when the file is simply not on disk — a
 *  restored preview tab or transcript reference pointing at a deleted/moved
 *  file, or a path under a cleared /tmp, is an expected outcome that the
 *  renderer already displays as "preview unavailable". Other errors still
 *  reject as before. */
export interface HermesReadFileErrorResult {
  ok: false
  error: string
  message: string
  path?: string
}

export interface HermesPreviewWatchOptions {
  connectionId?: string
  profile?: string
  sessionId?: string
}

export interface HermesPreviewWatch {
  id: string
  path: string
}

// What the "Start work" flow asks `git worktree add` for.
export interface HermesWorktreeAddOptions {
  name?: string
  branch?: string
  base?: string
  existingBranch?: string
  /** Skip the free-disk-space check: the user chose "Create anyway". */
  ignoreDiskSpace?: boolean
  /** Make a non-Git folder that already holds files a repo: the user agreed. */
  initGit?: boolean
}

// A real git worktree as reported by `git worktree list` (source of truth for
// the "Start work" flow), as opposed to the session-cwd-derived grouping above.
export interface HermesGitWorktree {
  path: string
  branch: null | string
  isMain: boolean
  detached: boolean
  locked: boolean
}

// A branch that the "convert a branch into a worktree" picker offers: the local
// heads, plus the remote-tracking refs that have no local branch yet.
// `checkedOut` means that a selection opens that checkout. `isDefault` means
// that a selection switches the main checkout, and does not make
// `.worktrees/main`. `isRemote` means that a selection first makes a local
// branch that tracks the remote one.
export interface HermesGitBranch {
  name: string
  checkedOut: boolean
  isDefault: boolean
  isRemote: boolean
  worktreePath: null | string
}

// A branch the new worktree can be based on: local heads + remote-tracking
// refs. `isRemote` distinguishes `origin/main` from a local `main` (the UI
// may show a remote glyph); `isDefault` flags origin/HEAD so the dialog can
// preselect it.
export interface HermesGitBaseBranch {
  name: string
  isRemote: boolean
  isDefault: boolean
}

// A single changed path from `git status --porcelain=v2`, classified by state
// so the coding rail / switcher can group + open the right diff.
export interface HermesRepoStatusFile {
  path: string
  staged: boolean
  unstaged: boolean
  untracked: boolean
  conflicted: boolean
}

// Compact working-tree status for the composer coding rail (parsed from
// `git status --porcelain=v2 --branch`).
export interface HermesRepoStatus {
  branch: null | string
  // The repo's trunk ("main" / "master" / …), so the UI can offer "branch off
  // the default" from anywhere. Null when no trunk is detected.
  defaultBranch: null | string
  detached: boolean
  ahead: number
  behind: number
  staged: number
  unstaged: number
  untracked: number
  conflicted: number
  // Total distinct changed paths (tracked modified + conflicts + untracked).
  changed: number
  // +/- line counts of tracked changes vs HEAD (staged + unstaged). Untracked
  // files aren't in the diff, so they don't contribute lines.
  added: number
  removed: number
  // Capped changed-file list (REPO_STATUS_FILE_CAP) for the diff/open actions.
  files: HermesRepoStatusFile[]
}

// Diff scope for the review pane, mirroring Codex: uncommitted working-tree
// changes, all changes vs the branch base, or everything since the current
// turn began.
export type HermesReviewScope = 'branch' | 'lastTurn' | 'uncommitted'

// One changed file in the review pane (status letter, +/- lines, staged flag).
export interface HermesReviewFile {
  path: string
  added: number
  removed: number
  // M(odified) A(dded) D(eleted) R(enamed) C(opied) U(nmerged) ?(untracked)
  status: string
  staged: boolean
}

export interface HermesReviewList {
  files: HermesReviewFile[]
  // The resolved base ref the scope diffed against (branch merge-base / turn
  // baseline), or null for the uncommitted scope.
  base: null | string
  // Uncommitted changes in the repo when `files` is capped; absent when every change is listed.
  total?: number
  // How many of those changes are wholly new folders, each reported as one row ending in `/`.
  newFolders?: number
}

// The branch's PR (if any) as reported by `gh pr view`.
export interface HermesReviewPr {
  url: string
  state: string
  number: number
}

// One repo's PRs as reported by `gh pr list`, each tied to the branch it was
// opened from — how a session row finds its own PR.
export interface HermesBranchPullRequest {
  branch: string
  draft: boolean
  number: number
  /** `open` | `closed` | `merged`, lowercased from gh. */
  state: string
  title: string
  url: string
}

export interface HermesRepoPullRequests {
  ghReady: boolean
  prs: HermesBranchPullRequest[]
}

// gh availability/auth + the current branch's PR — drives the review pane's PR
// button (disabled when gh isn't ready, "Open PR" vs "Create PR" otherwise).
export interface HermesReviewShipInfo {
  ghReady: boolean
  pr: HermesReviewPr | null
}

export interface HermesReadDirEntry {
  name: string
  path: string
  isDirectory: boolean
}

export interface HermesReadDirResult {
  entries: HermesReadDirEntry[]
  error?: string
}

export interface HermesPreviewFileChanged {
  id: string
  path: string
  url: string
}

/** Backend-provided source identity, not an authorization token. */
export interface HermesStagedUpload {
  install_id: string
  path: string
  profile_home: string
}

export interface HermesSelectPathsOptions {
  title?: string
  defaultPath?: string
  directories?: boolean
  multiple?: boolean
  /** Backend profile that produced defaultPath; Electron uses it for WSL gating. */
  profile?: string
  filters?: Array<{ name: string; extensions: string[] }>
}

export interface BackendExit {
  code: number | null
  signal: string | null
}
