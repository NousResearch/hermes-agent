import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-stylesheets'

import { createRoot } from 'react-dom/client'

import { OverlayView } from '@/app/overlays/overlay-view'
import { WindowControls } from '@/app/shell/window-controls'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n/context'
import { $connection } from '@/store/session'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'

// A redesign full-page card under the self-drawn Windows/Linux - □ ×, and two workspace page zones
// (one stripless, one with its own tab strip), under the app's real redesign cascade, for
// e2e/core/portal-page-drag.spec.ts.
window.hermesDesktop = {
  windowControls: {
    close: () => undefined,
    custom: true,
    isMaximized: () => false,
    minimize: () => undefined,
    toggleMaximize: () => undefined
  }
} as unknown as Window['hermesDesktop']

$connection.set({
  customWindowControls: true,
  isFullscreen: false,
  nativeOverlayWidth: 0
} as unknown as HermesConnection)
$shellChoice.set(true)
installShellAttribute()

function PageDragFixture() {
  return (
    <I18nProvider>
      <RootTooltipProvider>
        <WindowControls isFullscreen={false} isMaximized={false} />
        <OverlayView onClose={() => undefined}>
          <div style={{ padding: '0.75rem 1.5rem' }}>
            <button type="button">Create agent</button>
          </div>
        </OverlayView>
        <div data-testid="stripless-zone" data-tree-group="stripless" data-window-top="true" data-zone-page="true">
          <a href="#/connections">Connections</a>
          <iframe srcDoc="<button>Tab</button>" style={{ border: 0, height: 40, width: 200 }} title="Plugin page" />
        </div>
        <div
          data-testid="strip-zone"
          data-tree-group="strip"
          data-window-top="true"
          data-zone-header="true"
          data-zone-page="true"
        />
      </RootTooltipProvider>
    </I18nProvider>
  )
}

createRoot(document.getElementById('root')!).render(<PageDragFixture />)
