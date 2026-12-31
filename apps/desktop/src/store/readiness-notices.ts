import { translateNow } from '@/i18n'
import { providerDisplayName } from '@/lib/model-status-label'
import type { RuntimeReadinessResult } from '@/lib/runtime-readiness'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { dismissNotification, notify } from '@/store/notifications'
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

/** The route works again, so a notice raised while it did not goes. */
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
  notify({
    action: { label: translateNow('onboarding.otherProvider.chooseModel'), onClick: () => setModelPickerOpen(true) },
    id: OTHER_PROVIDER_NOTICE_ID,
    kind: 'warning',
    message: translateNow('onboarding.otherProvider.message', other),
    title: translateNow('onboarding.otherProvider.title', providerDisplayName(runtime.provider ?? ''))
  })
}
