import { translateNow } from '@/i18n'
import { providerDisplayName } from '@/lib/model-status-label'
import type { RuntimeReadinessResult } from '@/lib/runtime-readiness'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $notifications, dismissNotification, notify } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import { setModelPickerOpen } from '@/store/session'

// The selected model is the managed local runtime and its server is down (Desktop closed and took
// its server with it, still loading, or switched off). The provider IS set up, and provider sign-in
// cannot start a local server, so this never opens onboarding: the app stays usable, the status bar
// reads "inference unavailable", and a notice names the cause with the way forward.
const LOCAL_RUNTIME_UNAVAILABLE = 'local_runtime_unavailable'
const LOCAL_MODELS_ROUTE = '/settings?tab=providers&pview=local'

const LOCAL_RUNTIME_NOTICE_ID = 'local-runtime-unavailable'
const OTHER_PROVIDER_NOTICE_ID = 'chosen-provider-unavailable'

/** True while the verdict is "the local model server is down": a server that is starting or being
 *  switched back on announces nothing to this window, so the readiness tracker keeps re-checking. */
export function isLocalRuntimeUnavailable(runtime: RuntimeReadinessResult | null): boolean {
  return runtime?.ready === false && runtime.errorCode === LOCAL_RUNTIME_UNAVAILABLE
}

const shownOtherProvider = () => $notifications.get().find(item => item.id === OTHER_PROVIDER_NOTICE_ID)

/** Drops what the latest answered check no longer supports. An "other provider" notice still on view follows it. */
export function settleReadinessNotices(runtime: RuntimeReadinessResult) {
  const other = isLocalRuntimeUnavailable(runtime) || runtime.ready ? undefined : runtime.otherProvider
  const shown = shownOtherProvider()

  if (!isLocalRuntimeUnavailable(runtime)) {
    dismissNotification(LOCAL_RUNTIME_NOTICE_ID)
  }

  if (!other) {
    dismissNotification(OTHER_PROVIDER_NOTICE_ID)
  } else if (shown) {
    notifyOtherProvider(runtime, other)
  }
}

/** None of them holds any more: the route works, setup opens, or another profile is in front. */
export function dismissReadinessNotices() {
  dismissNotification(LOCAL_RUNTIME_NOTICE_ID)
  dismissNotification(OTHER_PROVIDER_NOTICE_ID)
}

// The Webapp has no Local models pane (the flag is Electron-only), so there the way forward it can
// offer is another model, and the sentence must not send the user to a pane they cannot open.
const WEBAPP_LOCAL_RUNTIME_DOWN =
  "The local model server isn't running. Install or start the runtime in the Hermes desktop app or run `hermes model` in a terminal, or choose another model."

// Desktop has the pane, so its notice names it next to the button that opens it.
const DESKTOP_LOCAL_RUNTIME_DOWN =
  "The local model server isn't running. Check Settings → Providers → Local models. If the runtime is missing, choose Install runtime."

export function notifyLocalRuntimeDown() {
  const pane = $localModelsEnabled.get()

  notify({
    action: pane
      ? { label: 'Open Local models', onClick: () => requestRoute(LOCAL_MODELS_ROUTE) }
      : { label: 'Choose another model', onClick: () => setModelPickerOpen(true) },
    id: LOCAL_RUNTIME_NOTICE_ID,
    kind: 'warning',
    message: pane ? DESKTOP_LOCAL_RUNTIME_DOWN : WEBAPP_LOCAL_RUNTIME_DOWN,
    title: 'Local model unavailable'
  })
}

/** The chosen provider lost its login while another connected one works: say so and offer its models. */
export function notifyOtherProvider(runtime: RuntimeReadinessResult, other: string) {
  const message = translateNow('onboarding.otherProvider.message', other)
  const title = translateNow('onboarding.otherProvider.title', providerDisplayName(runtime.provider ?? ''))
  const shown = shownOtherProvider()

  if (shown?.message === message && shown.title === title) {
    return
  }

  notify({
    action: { label: translateNow('onboarding.otherProvider.chooseModel'), onClick: () => setModelPickerOpen(true) },
    id: OTHER_PROVIDER_NOTICE_ID,
    kind: 'warning',
    message,
    title
  })
}
