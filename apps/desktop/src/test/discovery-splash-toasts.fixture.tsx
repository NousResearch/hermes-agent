import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-stylesheets'

import { createRoot } from 'react-dom/client'
import { MemoryRouter, Route } from 'react-router'

import { SplashCoveredRoutes } from '@/app/discovery/splash-layer'
import { NotificationStack } from '@/components/notifications'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n/context'
import { enGatewayAutostart } from '@/i18n/en_gateway_autostart'
import { considerFirstTimeSplash } from '@/store/first-time-splash'
import { notify, notifyError } from '@/store/notifications'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

$shellChoice.set(true)
installShellAttribute()
considerFirstTimeSplash('fresh')
notifyError(
  new Error('Could not install the gateway service because the login service is unavailable in this desktop session.'),
  enGatewayAutostart.applyFailed
)

if (new URLSearchParams(location.search).has('stack')) {
  for (let index = 1; index <= 6; index++) {
    notify({ kind: 'warning', message: `Additional notification ${index}` })
  }
}

createRoot(document.getElementById('root')!).render(
  <MemoryRouter>
    <ThemeProvider>
      <I18nProvider>
        <RootTooltipProvider>
          <div className="absolute inset-0 top-12 md:left-80" data-zone-pane="workspace">
            <SplashCoveredRoutes chat={<Route element={<p>Chat</p>} path="*" />} pages={null} />
          </div>
          <NotificationStack />
        </RootTooltipProvider>
      </I18nProvider>
    </ThemeProvider>
  </MemoryRouter>
)
