// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'

import ExplainerEmbed from './explainer-embed'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const TRACE = {
  title: 'POST /login trace',
  renderer: 'trace',
  samples: [{ label: 'request body', value: '{"user":"ada"}' }],
  sources: [{ path: 'src/auth/login.ts', line: 42 }],
  steps: [
    { from: 'Browser', to: 'API', label: 'POST /login', source: 0 },
    { from: 'API', to: 'DB', label: 'look up user', failure: { label: '401 Unauthorized' } },
    { from: 'API', to: 'Browser', label: 'Set-Cookie session' }
  ]
}

let root: HTMLElement

async function mount(spec: object) {
  await act(async () => {
    ;({ container: root } = render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <ExplainerEmbed code={JSON.stringify(spec)} />
      </I18nProvider>
    ))
  })
}

const stepStates = () =>
  Array.from(root.querySelectorAll('[data-slot="aui_explainer-steps"] > li')).map(li => li.getAttribute('data-state'))

it('steps the trace and toggles the failure path locally, with no network call', async () => {
  const fetchSpy = vi.fn()
  vi.stubGlobal('fetch', fetchSpy)
  await mount(TRACE)

  expect(screen.getByText('Sample input · request body')).toBeTruthy()
  expect(stepStates()).toEqual(['current', 'pending', 'pending'])

  fireEvent.click(screen.getByRole('button', { name: 'Next step' }))
  fireEvent.click(screen.getByRole('button', { name: 'Next step' }))
  expect(stepStates()).toEqual(['done', 'done', 'current'])

  fireEvent.click(screen.getByRole('button', { name: 'Failure path' }))
  expect(stepStates()).toEqual(['done', 'failed', 'skipped'])
  expect(screen.getByText(/401 Unauthorized/)).toBeTruthy()
  expect((screen.getByRole('button', { name: 'Next step' }) as HTMLButtonElement).disabled).toBe(true)

  fireEvent.click(screen.getByRole('button', { name: 'Failure path' }))
  expect(stepStates()).toEqual(['done', 'done', 'current'])
  fireEvent.click(screen.getByRole('button', { name: 'Failure path' }))
  fireEvent.click(screen.getByRole('button', { name: 'Restart' }))
  expect(stepStates()).toEqual(['current', 'pending', 'pending'])
  expect(screen.getByRole('button', { name: 'Failure path' }).getAttribute('aria-pressed')).toBe('false')
  expect(fetchSpy).not.toHaveBeenCalled()
})

it('renders a readable outline, not a plugin install, for an unsupported renderer', async () => {
  const fetchSpy = vi.fn()
  vi.stubGlobal('fetch', fetchSpy)
  await mount({ ...TRACE, renderer: 'atlas-genui' })

  expect(root.querySelector('[data-slot="aui_explainer-steps"]')).toBeNull()
  expect(screen.getByText(/“atlas-genui” renderer isn’t available here/).textContent).toContain('Nothing was installed')
  const outline = root.querySelector('[data-slot="aui_explainer-outline"]')!.textContent
  expect(outline).toContain('2. API → DB: look up user')
  expect(outline).toContain('✗ On failure: 401 Unauthorized')
  expect(fetchSpy).not.toHaveBeenCalled()
})

// Credentials a model can paste into a trace, in every field the card shows.
const SECRETS = ['example-pass', 's3cr3t-cookie', 'abcdef123456789', 'k3y-value', 'tok-9876543']

const SECRET_TRACE = {
  ...TRACE,
  samples: [{ label: 'request body', value: '{"user": "ada", "password": "example-pass"}' }],
  sources: [{ path: 'src/auth/login.ts?api_key=k3y-value', label: 'handler token=tok-9876543' }],
  steps: [
    TRACE.steps[0],
    { ...TRACE.steps[1], failure: { label: '401 Unauthorized', detail: 'sent Authorization: Bearer abcdef123456789' } },
    { from: 'API', to: 'Browser', label: 'Set-Cookie: session=s3cr3t-cookie' }
  ]
}

it('shows no credential inline, on the failure branch, in the outline or the source chips', async () => {
  await mount(SECRET_TRACE)
  fireEvent.click(screen.getByRole('button', { name: 'Next step' }))
  fireEvent.click(screen.getByRole('button', { name: 'Failure path' }))
  expect(root.querySelector('[data-slot="aui_explainer-failure"]')!.textContent).toContain('401 Unauthorized')
  const trace = root.innerHTML
  cleanup()
  await mount({ ...SECRET_TRACE, renderer: 'atlas-genui' })

  for (const shown of [trace, root.innerHTML]) {
    for (const secret of SECRETS) {
      expect(shown).not.toContain(secret)
    }
  }
})
