// @vitest-environment jsdom
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { expect, it, vi } from 'vitest'

import { ProfileSwitcher } from '@/components/ProfileSwitcher'
import { ProfileProvider } from '@/contexts/ProfileProvider'
import { I18nProvider } from '@/i18n'

import WorkflowsPage from './WorkflowsPage'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api', () => ({
  api: {
    getProfiles: async () => ({ profiles: ['default', 'career-advisor', 'research'].map(name => ({ name })) }),
    getActiveProfile: async () => ({ current: 'default', active: 'default' })
  },
  setManagementProfile: vi.fn(),
  fetchJSON: request
}))

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

it('honors a workflow deep link and lets the sidebar switch its profile', async () => {
  const workflows = {
    'career-advisor': { id: 'daily-intake', name: 'Daily Intake' },
    research: { id: 'research-intake', name: 'Research Intake' },
    default: { id: 'message-activity', name: 'Message Activity' }
  }
  request.mockImplementation(async (url: string) => {
    const { pathname, searchParams } = new URL(url, 'http://localhost')
    if (pathname !== '/api/workflows') return []
    const workflow = workflows[searchParams.get('profile') as keyof typeof workflows]
    return workflow
      ? [{ ...workflow, scenario: { version: 1, steps: [{ id: 'trigger', kind: 'trigger', config: {} }], edges: [] } }]
      : []
  })
  const router = createMemoryRouter(
    [
      {
        path: '/workflows',
        element: (
          <I18nProvider>
            <ProfileProvider>
              <ProfileSwitcher />
              <WorkflowsPage />
            </ProfileProvider>
          </I18nProvider>
        )
      }
    ],
    { initialEntries: ['/workflows?profile=career-advisor&workflow=daily-intake'] }
  )
  const container = document.createElement('div')
  document.body.append(container)
  const root = createRoot(container)
  const picker = () => container.querySelector<HTMLButtonElement>('#hermes-profile-switcher [role="combobox"]')!
  const workflowsPicker = () => container.querySelector<HTMLSelectElement>('[aria-label="Saved workflows"]')!

  async function switchProfile(name: string) {
    await act(async () => picker().click())
    const option = Array.from(container.querySelectorAll<HTMLElement>('[role="option"]')).find(
      item => item.textContent?.trim() === name
    )
    expect(option).toBeDefined()
    await act(async () => option!.click())
  }

  try {
    await act(async () => root.render(<RouterProvider router={router} />))
    await vi.waitFor(() => {
      expect(picker().textContent).toContain('career-advisor')
      expect(workflowsPicker().value).toBe('daily-intake')
      expect(new URLSearchParams(router.state.location.search).get('profile')).toBe('career-advisor')
    })

    await switchProfile('research')
    await vi.waitFor(() => {
      expect(picker().textContent).toContain('research')
      expect(workflowsPicker().textContent).toContain('Research Intake')
      expect(workflowsPicker().textContent).not.toContain('Daily Intake')
      expect(new URLSearchParams(router.state.location.search).get('profile')).toBe('research')
    })
    expect(request).toHaveBeenCalledWith('/api/workflows?profile=research', { method: 'GET' })

    await switchProfile('this dashboard (default)')
    await vi.waitFor(() => {
      expect(picker().textContent).toContain('this dashboard (default)')
      expect(workflowsPicker().textContent).toContain('Message Activity')
      expect(new URLSearchParams(router.state.location.search).has('profile')).toBe(false)
    })
    expect(request).toHaveBeenCalledWith('/api/workflows?profile=default', { method: 'GET' })
  } finally {
    await act(async () => root.unmount())
    router.dispose()
    container.remove()
  }
})
