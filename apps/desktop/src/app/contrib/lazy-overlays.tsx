import { type ComponentProps, lazy, Suspense } from 'react'

import type { ModelVisibilityOverlay as ModelVisibilityOverlayComponent } from '../model-visibility-overlay'
import { PageFrameFallback } from '../overlays/page-frame-fallback'
import type { SessionImportView as SessionImportViewComponent } from '../session-import'

// Rarely-opened overlays split into lazy chunks so they stay off the cold-start
// entry bundle (#174029).
const SendDiagnosticsHost = lazy(() =>
  import('@/components/send-diagnostics-dialog').then(mod => ({ default: mod.SendDiagnosticsHost }))
)
const CommandPalette = lazy(() => import('../command-palette').then(mod => ({ default: mod.CommandPalette })))
const ModelVisibilityOverlay = lazy(() =>
  import('../model-visibility-overlay').then(mod => ({ default: mod.ModelVisibilityOverlay }))
)
const PetGenerateOverlay = lazy(() =>
  import('../pet-generate/pet-generate-overlay').then(mod => ({ default: mod.PetGenerateOverlay }))
)
const PluginInstallModal = lazy(() =>
  import('../settings/plugin-install-modal').then(mod => ({ default: mod.PluginInstallModal }))
)
const SessionImportView = lazy(() =>
  import('../session-import').then(mod => ({ default: mod.SessionImportView }))
)
const UpdatesOverlay = lazy(() => import('../updates-overlay').then(mod => ({ default: mod.UpdatesOverlay })))

export function LazyContribOverlays(props: ComponentProps<typeof ModelVisibilityOverlayComponent>) {
  return (
    <Suspense fallback={null}>
      <ModelVisibilityOverlay {...props} />
      <UpdatesOverlay />
      <CommandPalette />
      <PluginInstallModal />
      <PetGenerateOverlay />
    </Suspense>
  )
}

export function LazySendDiagnosticsOverlay() {
  return (
    <Suspense fallback={null}>
      <SendDiagnosticsHost />
    </Suspense>
  )
}

export function LazySessionImportOverlay(props: ComponentProps<typeof SessionImportViewComponent>) {
  return (
    <Suspense fallback={<PageFrameFallback frame="page" onClose={props.onClose} />}>
      <SessionImportView {...props} />
    </Suspense>
  )
}
