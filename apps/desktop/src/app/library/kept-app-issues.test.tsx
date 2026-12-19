import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const listIssues = vi.fn()

vi.mock('@/store/kept-apps', () => ({
  bindKeptAppIssue: vi.fn(),
  fileKeptAppIssue: vi.fn(),
  listKeptAppIssues: (...args: unknown[]) => listIssues(...args),
  newActionRequestId: () => 'run-1',
  unbindKeptAppIssue: vi.fn()
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const { KeptAppIssues } = await import('./kept-app-issues')

const owner = { connectionId: 'local', key: 'local::default', profile: 'default' }
const viewer = { connectionId: 'shared', key: 'shared::default', profile: 'default' }

const ready = {
  agent: 'default',
  api: 'https://api.github.com',
  app_revision: 1,
  bindings: [
    {
      agent: 'default',
      api: 'https://api.github.com',
      app_revision: 1,
      approved_at: 0,
      id: 'i-1',
      label: 'File issue',
      repo: 'acme/tracker',
      status: 'ready'
    }
  ],
  filed: []
}

function denied() {
  return Object.assign(new Error('only the owner on this machine runs routines'), { code: 'permission_denied' })
}

function view(who: typeof owner) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <KeptAppIssues appId="a1" appTitle="Bug tracker" owner={who} />
    </I18nProvider>
  )
}

const controls = (root: HTMLElement) =>
  root.querySelectorAll('[data-issue-button], [data-slot^="kept-app-issue-"]').length

afterEach(() => {
  cleanup()
  listIssues.mockReset()
})

describe('KeptAppIssues owner gate', () => {
  it('draws no issue controls when the gateway refuses the read', async () => {
    listIssues.mockRejectedValue(denied())
    const { baseElement } = render(view(viewer))

    await waitFor(() => expect(listIssues).toHaveBeenCalledTimes(1))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(controls(baseElement)).toBe(0)
  })

  it('drops the owner controls when the same view switches to a viewer, even if the owner read lands late', async () => {
    let lateOwner!: (value: typeof ready) => void
    listIssues.mockResolvedValueOnce(ready)
    const { baseElement, rerender } = render(view(owner))
    await waitFor(() => expect(baseElement.querySelector('[data-issue-button="i-1"]')).not.toBeNull())

    listIssues.mockImplementationOnce(() => new Promise(resolve => (lateOwner = resolve)))
    rerender(view({ ...owner, key: 'local::default#2' })) // owner re-read still in flight
    listIssues.mockRejectedValueOnce(denied())
    rerender(view(viewer))
    await waitFor(() => expect(listIssues).toHaveBeenCalledTimes(3))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(controls(baseElement)).toBe(0)

    lateOwner(ready) // the stale owner answer must not bring the buttons back
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(controls(baseElement)).toBe(0)
  })
})
