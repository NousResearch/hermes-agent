// Webapp (browser-hosted) model selection of already-advertised Local models.
//
// The Electron-only `--local` launch flag gates local-runtime MANAGEMENT
// (status polling, downloads, Settings pane, setup offers, statusbar). It must
// not hide a `llamacpp` provider the backend already advertises as configured,
// or the web selectors disagree with the "Edit models" dialog. Native Desktop
// with the flag explicitly off keeps hiding it.
//
// Model rows below are test FIXTURES returned by a mocked options request; no
// real inference or llama.cpp server is involved.
import type { ModelOptionsResult } from '@hermes/shared'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { LocalSetupMenuRow } from '@/app/shell/local-setup-menu-row'
import { ModelCatalogMenu, type ModelMenuController } from '@/app/shell/model-catalog-menu'
import { useSystemResourcesStatusbarItem } from '@/app/shell/system-resources-statusbar'
import { ModelPickerDialog } from '@/components/model-picker'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { I18nProvider } from '@/i18n'
import type { BrowserHostGlobals } from '@/lib/platform'
import { $localModelsEnabled, localModelsEnabled, localModelsSelectable } from '@/store/local-models-flag'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import { localModelsKey, localModelsOwner } from '@/store/local-runtime-jobs'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import type { LocalRuntimeJob } from '@/types/hermes'

const hermes = vi.hoisted(() => ({
  getLocalCatalog: vi.fn(async () => ({ models: [] })),
  getLocalHardware: vi.fn(async () => ({})),
  getLocalModelsJobs: vi.fn(async () => ({ jobs: [] })),
  getLocalModelsStatus: vi.fn(async () => ({ loading: {} }))
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<object>()), ...hermes }))
vi.mock('@/lib/model-options', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestModelOptions: vi.fn()
}))

import { requestModelOptions } from '@/lib/model-options'

stubResizeObserver()
stubMenuDomApis()

const LOCAL_MODEL = 'Qwen3.6-27B-UD-Q4_K_XL'
// The menu prettifies ids; the same fixture row reads like this there.
const LOCAL_MENU_ROW = /Qwen3\.6 27B/i

const OPTIONS: ModelOptionsResult = {
  providers: [
    { slug: 'llamacpp', name: 'Local', models: [LOCAL_MODEL], authenticated: true },
    { slug: 'nous', name: 'Nous', models: ['fixture-remote-model'], authenticated: true }
  ]
}

const DOWNLOAD_JOB: LocalRuntimeJob = {
  job_id: 'dl-browser-guard',
  kind: 'model-download',
  target: 'Queued Local Download (Q4_K_XL)',
  model_id: 'queued-local-download',
  status: 'running',
  phase: 'downloading',
  detail: '',
  total_bytes: 100,
  done_bytes: 40,
  percent: 40,
  error: null
}

type Host = 'browser' | 'browser-bootstrap' | 'browser-local' | 'desktop-on' | 'desktop-off' | 'desktop-off-stale-global'

const browserWindow = (): Window & BrowserHostGlobals => window as Window & BrowserHostGlobals

// Reproduce each host's `window.hermesDesktop` shape:
//  - browser: the web bridge (no `localModelsEnabled` key) + its host marker; the atom
//    is false because the Electron preload flag is absent.
//  - browser-bootstrap: Webapp bootstrap global present before the bridge installs.
//  - browser-local: the installed bridge + host marker, with the atom set through the
//    real `localModelsEnabled()` on '?local=1' — the Webapp opt-in shape (#146401).
//  - desktop-*: the Electron preload publishes an explicit boolean and no marker.
function setHost(host: Host): void {
  const win = browserWindow()

  delete win.__HERMES_UI_SURFACE__
  delete win.__HERMES_AUTH_REQUIRED__
  delete window.document.documentElement.dataset.hermesDesktopHost
  Reflect.deleteProperty(window, 'hermesDesktop')

  if (host === 'browser' || host === 'browser-local') {
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: {} })
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  } else if (host === 'browser-bootstrap') {
    win.__HERMES_UI_SURFACE__ = 'webapp'
  } else {
    const enabled = host === 'desktop-on'

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { localModelsEnabled: enabled } })

    if (host === 'desktop-off-stale-global') {
      win.__HERMES_UI_SURFACE__ = 'webapp'
    }
  }

  $localModelsEnabled.set(
    host === 'desktop-on' || (host === 'browser-local' && localModelsEnabled(window.hermesDesktop, '?local=1'))
  )
}

let client: QueryClient

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  vi.mocked(requestModelOptions).mockResolvedValue(OPTIONS)
})

afterEach(() => {
  cleanup()
  client.clear()
  delete browserWindow().__HERMES_UI_SURFACE__
  delete browserWindow().__HERMES_AUTH_REQUIRED__
  delete window.document.documentElement.dataset.hermesDesktopHost
  Reflect.deleteProperty(window, 'hermesDesktop')
  $localModelsEnabled.set(false)
  $shellChoice.set(null)
  vi.clearAllMocks()
})

function renderPicker(onSelect = vi.fn()) {
  render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <ModelPickerDialog
          currentModel="fixture-remote-model"
          currentProvider="nous"
          onOpenChange={() => undefined}
          onSelect={onSelect}
          open
        />
      </I18nProvider>
    </QueryClientProvider>
  )

  return onSelect
}

function makeController(select = vi.fn()): ModelMenuController {
  return {
    applyPreset: vi.fn(),
    current: { effort: '', fast: false, model: '', provider: '' },
    presetFor: () => ({}),
    select,
    setOptions: vi.fn()
  }
}

function renderMenu(controller = makeController()) {
  const result = render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <DropdownMenu open>
          <DropdownMenuContent>
            <ModelCatalogMenu controller={controller} header={<LocalSetupMenuRow owner={{ profile: 'default' }} />} />
          </DropdownMenuContent>
        </DropdownMenu>
      </I18nProvider>
    </QueryClientProvider>
  )

  return { controller, result }
}

describe('Webapp (no Electron preload flag): configured Local models are selectable', () => {
  beforeEach(() => setHost('browser'))

  it('ModelPickerDialog shows and selects the advertised Local model', async () => {
    const onSelect = renderPicker()

    const row = await screen.findByText(LOCAL_MODEL)

    fireEvent.click(row)
    expect(onSelect).toHaveBeenCalledWith({ provider: 'llamacpp', model: LOCAL_MODEL })
  })

  it.each([
    ['Portal', true],
    ['Classic', false]
  ] as const)('%s shell: ModelCatalogMenu shows and selects the advertised Local model', async (_shell, portal) => {
    $shellChoice.set(portal)
    const select = vi.fn()

    renderMenu(makeController(select))

    fireEvent.click(await screen.findByText(LOCAL_MENU_ROW))
    await waitFor(() => expect(select).toHaveBeenCalledWith(LOCAL_MODEL, 'llamacpp', undefined))
  })

  it('recognizes Webapp bootstrap globals before the browser host marker is written', async () => {
    setHost('browser-bootstrap')
    expect(localModelsSelectable()).toBe(true)

    renderPicker()
    expect(await screen.findByText(LOCAL_MODEL)).toBeTruthy()
    cleanup()

    renderMenu()
    expect(await screen.findByText(LOCAL_MENU_ROW)).toBeTruthy()
  })

  it('keeps local-runtime management, downloads, setup offer, and statusbar off in the browser', async () => {
    // Boundary, no opt-in (#146401): the browser bridge is installed but the
    // URL carries no `?local=1`, so every management surface stays off. The
    // mirror case below pins the opt-in side of the same boundary.
    client.setQueryData(localModelsKey(localModelsOwner(), 'jobs'), [DOWNLOAD_JOB])

    renderPicker()
    await screen.findByText(LOCAL_MODEL)
    expect(screen.queryByText(DOWNLOAD_JOB.target)).toBeNull()

    renderMenu()
    await screen.findAllByText(LOCAL_MENU_ROW)
    expect(screen.queryByText(DOWNLOAD_JOB.target)).toBeNull()
    expect(window.document.querySelector('[data-slot="model-menu-local-setup"]')).toBeNull()

    const { result: statusbar } = renderHook(() => useSystemResourcesStatusbarItem())

    expect(statusbar.current.hidden).toBe(true)
    expect(statusbar.current.toggleLabel).toBeUndefined()

    expect(hermes.getLocalModelsStatus).not.toHaveBeenCalled()
    expect(hermes.getLocalModelsJobs).not.toHaveBeenCalled()
    expect(hermes.getLocalCatalog).not.toHaveBeenCalled()
    expect(hermes.getLocalHardware).not.toHaveBeenCalled()
  })

  it('opts the statusbar in when the Webapp URL carries ?local=1, bridge installed', async () => {
    // The same installed bridge shape as the test above, but the atom is
    // computed through the real localModelsEnabled() on '?local=1' — the
    // statusbar shows, carries its toggle, and starts polling hardware.
    setHost('browser-local')
    $statusbarHiddenIds.set([])

    const { result, unmount } = renderHook(() => useSystemResourcesStatusbarItem())

    await waitFor(() => expect(result.current.hidden).toBe(false))
    expect(result.current.toggleLabel).toBeTruthy()
    expect(hermes.getLocalHardware).toHaveBeenCalled()

    unmount()
  })

  it('recomputes visible Local rows when localModelsSelectable() flips across a re-render', async () => {
    setHost('desktop-off')
    const controller = makeController()
    const { result } = renderMenu(controller)

    await screen.findByText(/fixture remote model/i)
    expect(screen.queryByText(LOCAL_MENU_ROW)).toBeNull()

    setHost('browser')
    result.rerender(
      <QueryClientProvider client={client}>
        <I18nProvider>
          <DropdownMenu open>
            <DropdownMenuContent>
              <ModelCatalogMenu controller={controller} header={<LocalSetupMenuRow owner={{ profile: 'default' }} />} />
            </DropdownMenuContent>
          </DropdownMenu>
        </I18nProvider>
      </QueryClientProvider>
    )

    expect(await screen.findByText(LOCAL_MENU_ROW)).toBeTruthy()
  })
})

describe('native Desktop with the local-models flag explicitly off: Local stays hidden', () => {
  it.each(['desktop-off', 'desktop-off-stale-global'] as const)(
    '%s: ModelPickerDialog hides the Local provider',
    async host => {
      setHost(host)
      expect(localModelsSelectable()).toBe(false)
      renderPicker()
      await screen.findByText('fixture-remote-model', { selector: '*' })
      expect(screen.queryByText(LOCAL_MODEL)).toBeNull()
    }
  )

  it.each(['desktop-off', 'desktop-off-stale-global'] as const)(
    '%s: ModelCatalogMenu hides the Local provider',
    async host => {
      setHost(host)
      expect(localModelsSelectable()).toBe(false)
      renderMenu()
      await screen.findByText(/fixture remote model/i)
      expect(screen.queryByText(LOCAL_MENU_ROW)).toBeNull()
    }
  )
})

describe('native Desktop with the local-models flag on: unchanged', () => {
  it('ModelPickerDialog shows the Local model', async () => {
    setHost('desktop-on')
    renderPicker()
    expect(await screen.findByText(LOCAL_MODEL)).toBeTruthy()
  })

  it('ModelCatalogMenu shows the Local model', async () => {
    setHost('desktop-on')
    renderMenu()
    expect(await screen.findByText(LOCAL_MENU_ROW)).toBeTruthy()
  })
})
