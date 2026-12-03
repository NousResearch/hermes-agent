import '@/styles.css'
import '@/app/redesign/tokens/index.css'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { installArtworkAttributes } from '@/app/redesign/artwork'
import { StatusLabel } from '@/app/redesign/status-label'
import { AppearanceOverview } from '@/app/settings/appearance-overview'
import { I18nProvider } from '@/i18n'
import { installPortalAccentAttribute } from '@/store/portal-accent'
import { $shellChoice } from '@/store/shell-variant'
import { setChatFontFamilyFromConfig } from '@/themes/chat-font'
import { ThemeProvider } from '@/themes/context'

// Deliberately no desktop bridge or backend: preferences live only in this test browser context.
document.documentElement.dataset.shell = 'portal'
$shellChoice.set(true)
installPortalAccentAttribute()
installArtworkAttributes()
const params = new URLSearchParams(location.search)
const locale = params.get('locale') ?? 'en'
setChatFontFamilyFromConfig(params.get('font'))
const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

createRoot(document.getElementById('root')!).render(
  <QueryClientProvider client={client}>
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale={locale}>
        <ThemeProvider>
          <div data-testid="appearance-column" style={{ width: '320px' }}>
            <AppearanceOverview advanced={null} />
            <StatusLabel>Connected</StatusLabel>
          </div>
        </ThemeProvider>
      </I18nProvider>
    </MemoryRouter>
  </QueryClientProvider>
)
