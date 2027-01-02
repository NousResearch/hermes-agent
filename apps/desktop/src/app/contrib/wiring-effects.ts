import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'
import type { NavigateFunction } from 'react-router'

import { syncBrowserNewChatUrl } from '@/lib/browser-session-url'
import { warnIfConfigIssues } from '@/store/config-issues-warning'
import { $configSaved } from '@/store/config-saved'
import { $committedDraftOwner, $freshSessionServed, clearPendingDraftPick } from '@/store/draft-url-sync'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $freshSessionRequestOptions,
  currentNewChatIntent,
  markFreshSessionServed,
  refreshActiveProfile
} from '@/store/profile'
import {
  $activeSessionId,
  $bareComposerWriteSeq,
  $selectedStoredSessionId,
  getComposerSelectionScope
} from '@/store/session'

import { resetProjectTreeState } from '../right-sidebar/files/use-project-tree'
import { isNewChatRoute, NEW_CHAT_ROUTE, SETTINGS_ROUTE } from '../routes'

import { $restartPreviewServer } from './panes'

type RestartPreviewServer = NonNullable<ReturnType<typeof $restartPreviewServer.get>>

// Palette "Keyboard shortcuts" entry dispatches a custom event (contributions
// don't have router access); listen and navigate to the settings keybinds tab.
export function useOpenKeybindsListener(navigate: NavigateFunction) {
  useEffect(() => {
    const onOpenKeybinds = () => navigate(`${SETTINGS_ROUTE}?tab=keybinds`)
    window.addEventListener('hermes:open-keybinds', onOpenKeybinds)

    return () => window.removeEventListener('hermes:open-keybinds', onOpenKeybinds)
  }, [navigate])
}

// Dev-only: install the credit-notice demo trigger (Ctrl+Shift+C / ⌘K palette
// / window.__creditsDemo). Dynamic import inside the DEV guard so the module
// is dropped from production builds.
export function useCreditsNoticeDemo() {
  useEffect(() => {
    if (!import.meta.env.DEV) {
      return
    }

    let dispose: (() => void) | undefined

    void import('./dev/credits-notice-demo').then(m => {
      dispose = m.installCreditsNoticeDemo()
    })

    return () => dispose?.()
  }, [])
}

// Expose the restart handler to the preview pane contribution (module
// boundary crossed via atom — contrib-panes can't import wiring.tsx).
export function usePublishRestartPreviewServer(restartPreviewServer: RestartPreviewServer) {
  useEffect(() => {
    $restartPreviewServer.set(restartPreviewServer)

    return () => $restartPreviewServer.set(null)
  }, [restartPreviewServer])
}

type FreshSessionStarter = (options: { preserveProfileSwitch: true; preserveRoute?: boolean }) => void

// A profile switch/create drops to a fresh new-session draft so the
// previously open session doesn't bleed across contexts. Skip initial value.
export function useFreshSessionRequest(startFreshSessionDraft: FreshSessionStarter) {
  const freshSessionRequest = useStore($freshSessionRequest)
  const lastFreshRef = useRef(freshSessionRequest)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (freshSessionRequest !== lastFreshRef.current) {
      lastFreshRef.current = freshSessionRequest
      startFreshSessionDraft({ ...$freshSessionRequestOptions.get(), preserveProfileSwitch: true })
    }

    // Whoever asked for this draft (host.newChat) can now show what follows
    // it without the reset's notice sweep taking it away.
    markFreshSessionServed(freshSessionRequest)
  }, [freshSessionRequest, startFreshSessionDraft])
}

export function useBrowserDraftUrlSync(
  navigate: NavigateFunction,
  locationPathname: string,
  selectedStoredSessionId: null | string,
  activeSessionId: null | string
) {
  const committed = useStore($committedDraftOwner)
  const served = useStore($freshSessionServed)
  const handledSequenceRef = useRef(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot sequence watermark, not an atom mirror
  useEffect(() => {
    if (!committed || committed.sequence <= handledSequenceRef.current) {
      return
    }

    if (currentNewChatIntent() !== committed.intent) {
      handledSequenceRef.current = committed.sequence
      clearPendingDraftPick(committed.intent)

      return
    }

    if (served < committed.request) {
      return
    }

    if (selectedStoredSessionId || activeSessionId || $selectedStoredSessionId.get() || $activeSessionId.get()) {
      const liveSession = Boolean($selectedStoredSessionId.get() || $activeSessionId.get())

      if (liveSession) {
        handledSequenceRef.current = committed.sequence
        clearPendingDraftPick(committed.intent)
      }

      return
    }

    if (!isNewChatRoute(locationPathname)) {
      // HashRouter updates window.location.hash before React commits the transition to '/'.
      const rawHash = typeof window === 'undefined' ? '' : window.location.hash.replace(/^#/, '') || NEW_CHAT_ROUTE

      if (isNewChatRoute(rawHash)) {
        return
      }

      handledSequenceRef.current = committed.sequence
      clearPendingDraftPick(committed.intent)

      return
    }

    handledSequenceRef.current = committed.sequence
    syncBrowserNewChatUrl(committed.route, navigate)
    clearPendingDraftPick(committed.intent)
  }, [activeSessionId, committed, locationPathname, navigate, selectedStoredSessionId, served])
}

export function useFreshSessionSync(
  startFreshSessionDraft: FreshSessionStarter,
  navigate: NavigateFunction,
  locationPathname: string,
  selectedStoredSessionId: null | string,
  activeSessionId: null | string
) {
  useFreshSessionRequest(startFreshSessionDraft)
  useBrowserDraftUrlSync(navigate, locationPathname, selectedStoredSessionId, activeSessionId)
}

/** A setting changed from a chat reply reaches the live stores the way a Settings save does. */
function useConfigSavedRefresh(refreshHermesConfig: () => Promise<unknown>) {
  useEffect(() => $configSaved.listen(() => void refreshHermesConfig()), [refreshHermesConfig])
}

// Swapping the live gateway to another source or profile must re-pull that
// source's model/config/profile state. Two sources commonly both expose a
// `default` profile, so profile alone is not a sufficient identity.
export function useGatewayScopeRefresh(
  activeConnectionId: null | string,
  activeGatewayProfile: string,
  refreshCurrentModel: (force: boolean, invalidateInFlight?: boolean) => Promise<unknown>,
  refreshHermesConfig: (force?: boolean) => Promise<unknown>
) {
  useConfigSavedRefresh(refreshHermesConfig)

  const gatewayScope = `${activeConnectionId ?? ''}\0${activeGatewayProfile}`
  const lastGatewayScopeRef = useRef({
    connectionId: activeConnectionId,
    profile: activeGatewayProfile,
    scope: gatewayScope
  })
  // The bare keys are the default profile's until another profile of a nameless descriptor saves into them.
  const barePickOwnerRef = useRef(
    getComposerSelectionScope() === '' && activeConnectionId ? activeGatewayProfile : 'default'
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- subscribes to write-sequence events, not mirroring reactive state into a ref
  useEffect(() => {
    // Record whichever local profile actually saved a model/source into the shared
    // bare scope (''), not merely the last profile visited while a refresh was pending.
    return $bareComposerWriteSeq?.listen?.(() => {
      barePickOwnerRef.current = $activeGatewayProfile.get()
    })
  }, [])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const prev = lastGatewayScopeRef.current

    if (gatewayScope === prev.scope) {
      return
    }

    const nextComposerScope = getComposerSelectionScope()

    lastGatewayScopeRef.current = {
      connectionId: activeConnectionId,
      profile: activeGatewayProfile,
      scope: gatewayScope
    }

    // Initial cold-boot connection hydration (null -> resolved connection id, for
    // either default or remembered non-default local profiles) is not a backend swap.
    // Per-owner scoped storage (.registry.<conn>.<profile> / .remote.*) owns its own
    // sticky pick, while the shared bare scope ('') belongs to whichever local profile
    // saved the current pick: returning to that owner keeps its pick (even if another
    // profile was visited with an unfinished refresh), whereas entering bare '' for a
    // different local profile force-reseeds its Settings default.
    const isInitialConnectionHydration = !prev.connectionId && Boolean(activeConnectionId)

    if (isInitialConnectionHydration && nextComposerScope === '') {
      barePickOwnerRef.current = activeGatewayProfile
    }

    const forceModelReseed =
      !isInitialConnectionHydration && nextComposerScope === '' && barePickOwnerRef.current !== activeGatewayProfile

    // Always advance the model-refresh epoch on every scope change so slow in-flight
    // responses from an earlier profile/owner stand down even when force is false.
    void refreshCurrentModel(forceModelReseed, true)
    void refreshHermesConfig(true)
    void refreshActiveProfile()
    // Boot checks only the first agent; each pick has its own config.yaml.
    void warnIfConfigIssues()
    resetProjectTreeState()
  }, [activeConnectionId, activeGatewayProfile, gatewayScope, refreshCurrentModel, refreshHermesConfig])
}
