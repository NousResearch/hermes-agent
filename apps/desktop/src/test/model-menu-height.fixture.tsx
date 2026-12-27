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

/**
 * Geometry fixture for the composer model menu: the real `ModelPill` opens the
 * real `ModelCatalogMenu` in its production `DropdownMenuContent`, with a fake
 * catalog request instead of a gateway. The spec reads painted geometry, so
 * these must stay the real components: a copy of the menu markup would test
 * the fixture, not the app.
 *
 * `?shell=classic|portal` picks the shell; `?providers=N&models=M` sizes the
 * catalog.
 */

const params = new URLSearchParams(window.location.search)
const shell = params.get('shell') === 'classic' ? 'classic' : 'portal'
const providerCount = Number(params.get('providers') ?? '2')
const modelCount = Number(params.get('models') ?? '50')

if (shell === 'portal') {
  document.documentElement.dataset.shell = 'portal'
  $shellChoice.set(true)
} else {
  delete document.documentElement.dataset.shell
  $shellChoice.set(false)
}

document.documentElement.classList.add('dark')
$localModelsEnabled.set(false)

const PROVIDER_NAMES = ['Aurora Labs', 'Borealis', 'Cascade', 'Delta Works']

const providers = Array.from({ length: providerCount }, (_, providerIndex) => {
  const slug = `fixture-${providerIndex + 1}`

  return {
    models: Array.from(
      { length: modelCount },
      (_, modelIndex) => `${slug}/model-${String(modelIndex + 1).padStart(2, '0')}`
    ),
    name: PROVIDER_NAMES[providerIndex] ?? `Provider ${providerIndex + 1}`,
    slug
  }
})

const current = { model: providers[0]!.models[0]!, provider: providers[0]!.slug }

const request = async <T,>(method: string): Promise<T> => {
  if (method === 'model.options') {
    return { providers } as T
  }

  throw new Error(`unexpected request: ${method}`)
}

const controller: ModelMenuController = {
  applyPreset: () => {},
  current: { effort: '', fast: false, ...current },
  presetFor: () => ({}),
  select: () => {},
  setOptions: () => {}
}

// The composer menu's real chrome: a setup row above the search bar, and below the list the
// compare/agents block plus the footer rows. Its height is what the list competes with, so the
// fixture models it rather than leaving two tidy rows that flatter the available space.
const header = (
  <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
    Use a local or custom model
  </DropdownMenuItem>
)

const footer = (
  <>
    <div className="flex flex-col gap-0.5 px-2.5 py-2">
      <span className="text-xs text-(--ui-text-tertiary)">Compare answers from several models</span>
      <span className="text-xs text-(--ui-text-tertiary)">Agents: reviewer, researcher</span>
      <span className="text-xs text-(--ui-text-tertiary)">Add custom model…</span>
    </div>
    <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
      Follow default model
    </DropdownMenuItem>
    <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
      Refresh models
    </DropdownMenuItem>
    <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
      Edit models…
    </DropdownMenuItem>
  </>
)

const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

function Fixture() {
  return (
    <QueryClientProvider client={client}>
      <div className="flex h-full items-end justify-end p-4">
        <ModelPill
          disabled={false}
          model={{
            canSwitch: true,
            modelMenuContent: (
              <ModelCatalogMenu
                controller={controller}
                footer={footer}
                header={header}
                profile="default"
                request={request}
                sessionId={null}
              />
            ),
            ...current
          }}
        />
      </div>
    </QueryClientProvider>
  )
}

createRoot(document.getElementById('root')!).render(<Fixture />)
