import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-floating.css'

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createRoot } from 'react-dom/client'

import { ModelPill } from '@/app/chat/composer/model-pill'
import { dropdownMenuRow, ModelCatalogMenu, type ModelMenuController } from '@/app/shell/model-catalog-menu'
import { DropdownMenuItem } from '@/components/ui/dropdown-menu'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $shellChoice } from '@/store/shell-variant'
import { portalTheme } from '@/themes/portal'

/**
 * Geometry fixture for the composer model menu: the real `ModelPill` opens the
 * real `ModelCatalogMenu` (the production DropdownMenuContent class and footer
 * rows included), with a fake catalog request instead of a gateway. The spec
 * reads painted heights, so this must stay the real components — a copy of the
 * menu markup would test the fixture, not the app.
 */

const params = new URLSearchParams(window.location.search)
const shell = params.get('shell') === 'classic' ? 'classic' : 'portal'
const rowCount = Number(params.get('rows') ?? '60')

if (shell === 'portal') {
  document.documentElement.dataset.shell = 'portal'
  $shellChoice.set(true)
} else {
  delete document.documentElement.dataset.shell
  $shellChoice.set(false)
}

document.documentElement.classList.add('dark')
document.documentElement.dataset.hermesDesktopHost = 'browser'
$localModelsEnabled.set(false)

const palette = portalTheme.darkColors ?? portalTheme.colors
const rootStyle = document.documentElement.style
rootStyle.setProperty('--theme-foreground', palette.foreground)
rootStyle.setProperty('--theme-primary', palette.primary)
rootStyle.setProperty('--theme-secondary', palette.secondary)
rootStyle.setProperty('--theme-accent-soft', palette.accent)
rootStyle.setProperty('--theme-background-seed', palette.background)
rootStyle.setProperty('--theme-card-seed', palette.card)
rootStyle.setProperty('--theme-elevated-seed', palette.popover)
rootStyle.setProperty('--ui-base', palette.foreground)
rootStyle.setProperty('--background', palette.background)
rootStyle.setProperty('--foreground', palette.foreground)
rootStyle.setProperty('--card', palette.card)
rootStyle.setProperty('--card-foreground', palette.cardForeground)
rootStyle.setProperty('--border', palette.border)
rootStyle.setProperty('--muted-foreground', palette.mutedForeground)
rootStyle.setProperty('--destructive', palette.destructive)
rootStyle.setProperty('--ui-chat-surface-background', palette.background)
rootStyle.setProperty('--ui-text-primary', palette.foreground)
rootStyle.setProperty('--ui-text-secondary', palette.mutedForeground)
rootStyle.setProperty('--ui-text-tertiary', palette.mutedForeground)
rootStyle.setProperty('--ui-stroke-tertiary', palette.border)
rootStyle.setProperty('--ui-stroke-secondary', palette.border)

const models = Array.from({ length: rowCount }, (_, index) => `fixture/model-${String(index + 1).padStart(2, '0')}`)

const catalog = { providers: [{ models, name: 'Aurora Labs', slug: 'fixture' }] }

const request = async <T,>(method: string): Promise<T> => {
  if (method === 'model.options') {
    return catalog as T
  }

  throw new Error(`unexpected request: ${method}`)
}

const controller: ModelMenuController = {
  applyPreset: () => {},
  current: { effort: '', fast: false, model: models[0]!, provider: 'fixture' },
  presetFor: () => ({}),
  select: () => {},
  setOptions: () => {}
}

const footer = (
  <>
    <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
      Follow default model
    </DropdownMenuItem>
    <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
      Refresh models
    </DropdownMenuItem>
  </>
)

const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

function Fixture() {
  return (
    <QueryClientProvider client={client}>
      <div
        style={{
          alignItems: 'flex-end',
          display: 'flex',
          height: '100vh',
          justifyContent: 'flex-end',
          padding: 16
        }}
      >
        <ModelPill
          disabled={false}
          model={{
            canSwitch: true,
            model: models[0]!,
            modelMenuContent: (
              <ModelCatalogMenu
                controller={controller}
                footer={footer}
                profile="default"
                request={request}
                sessionId={null}
              />
            ),
            provider: 'fixture'
          }}
        />
      </div>
    </QueryClientProvider>
  )
}

createRoot(document.getElementById('root')!).render(<Fixture />)
