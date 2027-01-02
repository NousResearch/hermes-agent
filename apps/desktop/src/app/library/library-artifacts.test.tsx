import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HostedArtifact, HostedArtifactsAnswer } from '@/api/hosted-artifacts'
import { $accountFeatures } from '@/store/account-features'
import { $hostedArtifacts, hostedArtifactAt, hostedArtifactTarget } from '@/store/hosted-artifact-list'
import { _resetHostedArtifactsForTests, learnHostedArtifacts } from '@/store/hosted-artifacts'
import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $shellChoice } from '@/store/shell-variant'

import { LibraryPage } from './library-page'

const api = vi.hoisted(() => ({
  getAccountFeatures: vi.fn(),
  getHostedArtifactPass: vi.fn(),
  getHostedArtifacts: vi.fn(),
  getHostedArtifactThumbnail: vi.fn()
}))

vi.mock('@/api/hosted-artifacts', () => api)
vi.mock('@/api/library-items', () => ({ getLibraryItems: vi.fn().mockResolvedValue({ items: [] }) }))

const PORTAL = 'https://portal.example.test'
const PICTURE = 'data:image/jpeg;base64,AA=='

const artifact = (id: string, title: string, extra: Partial<HostedArtifact> = {}): HostedArtifact => ({
  audience: 'private',
  created_at: 1000,
  head_version: 1,
  id,
  relation: 'owner',
  title,
  updated_at: 1000,
  ...extra
})

const PLAN = artifact('art_plan', 'Launch plan')

const answer = (items: HostedArtifact[], problem: HostedArtifactsAnswer['problem'] = null): HostedArtifactsAnswer => ({
  checked_at: 1000,
  items,
  portal_url: PORTAL,
  problem,
  view_only: true
})

/** jsdom delivers no intersections: every cover here is in view as soon as it is watched. */
class InViewObserver {
  constructor(private readonly onChange: IntersectionObserverCallback) {}
  observe(target: Element) {
    this.onChange([{ isIntersecting: true, target } as IntersectionObserverEntry], this as unknown as IntersectionObserver)
  }
  unobserve() {}
  disconnect() {}
}

beforeEach(() => {
  $shellChoice.set(true)
  vi.stubGlobal('IntersectionObserver', InViewObserver)
  vi.stubGlobal('hermesDesktop', { signHostedArtifactViewer: vi.fn() })
  $accountFeatures.set({ local: ['hosted-artifacts'] })
  api.getAccountFeatures.mockResolvedValue(['hosted-artifacts'])
  api.getHostedArtifactPass.mockResolvedValue({ api_origin: PORTAL, expires_in: 300, token: 'pass', view_only: true })
  api.getHostedArtifacts.mockResolvedValue(answer([PLAN]))
  api.getHostedArtifactThumbnail.mockResolvedValue(PICTURE)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetHostedArtifactsForTests()
  _resetLibraryItemsForTests()
  $accountFeatures.set({})
})

const mount = () =>
  render(
    <MemoryRouter initialEntries={['/?tab=artifact']}>
      <LibraryPage />
    </MemoryRouter>
  )

const shown = (container: HTMLElement) => ({
  pictures: container.querySelectorAll('.library-artifact-cover img').length,
  titles: screen.queryAllByText('Launch plan').length,
  viewer: container.querySelectorAll('.hosted-artifact-view').length
})

/** The artifact's card; its menu button is named after it too. */
const card = async () => (await screen.findAllByRole('button', { name: /Launch plan/ }))[0]

/** The Library with one artifact listed, its picture drawn, and that artifact open. */
async function opened() {
  const view = mount()

  fireEvent.click(await card())
  await waitFor(() => expect(view.container.querySelector('.hosted-artifact-view')).toBeTruthy())

  return view.container
}

it('keeps the artifacts through an unreachable service, and clears them when the account loses them', async () => {
  const container = await opened()

  api.getHostedArtifacts.mockResolvedValue(answer([PLAN], 'offline'))
  await act(async () => void window.dispatchEvent(new Event('focus')))
  expect(shown(container).viewer).toBe(1)
  expect($hostedArtifacts.get().local.items).toEqual([PLAN])

  // Signed out in another window: the gateway no longer names the feature.
  api.getAccountFeatures.mockResolvedValue([])
  await act(async () => void window.dispatchEvent(new Event('focus')))

  await waitFor(() => expect(shown(container)).toEqual({ pictures: 0, titles: 0, viewer: 0 }))
  expect(screen.queryByRole('tab', { name: /Artifacts/ })).toBeNull()
  expect($hostedArtifacts.get().local.items).toEqual([])
})

it.each([
  ['the service refuses the sign-in', () => api.getHostedArtifacts.mockResolvedValue(answer([], 'refused'))],
  ['the gateway has no artifacts for it', () => api.getHostedArtifacts.mockRejectedValue(new Error('404: Not Found'))]
])('clears the artifacts and the open one on Refresh when %s', async (_name, refuse) => {
  const view = mount()

  await card()
  await waitFor(() => expect(shown(view.container).pictures).toBe(1))
  fireEvent.click((await card()))
  await waitFor(() => expect(view.container.querySelector('.hosted-artifact-view')).toBeTruthy())

  refuse()
  fireEvent.keyDown(view.container, { key: 'r' })

  await waitFor(() => expect(shown(view.container)).toEqual({ pictures: 0, titles: 0, viewer: 0 }))
  // Nor is its address an artifact's any more: the tab that shows one beside a chat closes on this.
  expect(hostedArtifactAt(`${PORTAL}/a/art_plan`)).toBeNull()
})

it.each([
  ['the account features', () => api.getAccountFeatures.mockRejectedValue(new Error('timed out'))],
  ['the kept list', () => api.getHostedArtifacts.mockRejectedValue(new Error('timed out'))]
])('keeps an artifact address out of the Browser while %s cannot be read', async (_name, fail) => {
  const url = `${PORTAL}/a/art_plan`
  const target = () => hostedArtifactTarget({ kind: 'url', label: '', source: url, url })

  // A connection this window has never read.
  $accountFeatures.set({})
  _resetHostedArtifactsForTests()
  fail()
  await learnHostedArtifacts('local')
  expect(target()?.kind).toBe('hosted')

  api.getAccountFeatures.mockResolvedValue([])
  await learnHostedArtifacts('local')
  expect(target()).toBeNull()
})

it('shows no picture of an artifact that was suspended after its picture was drawn', async () => {
  const view = mount()

  await card()
  await waitFor(() => expect(shown(view.container).pictures).toBe(1))

  api.getHostedArtifacts.mockResolvedValue(answer([{ ...PLAN, suspended: true }]))
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))

  await screen.findByText(/Suspended/)
  expect(shown(view.container).pictures).toBe(0)
})

it('counts and saves the artifacts the filters leave, and View all shows the whole shelf', async () => {
  Element.prototype.scrollIntoView = vi.fn()
  api.getHostedArtifacts.mockResolvedValue(answer([PLAN, artifact('art_theirs', 'Plan of theirs', { relation: 'reader' })]))
  mount()
  await card()

  const pick = async (from: string, option: string) => {
    fireEvent.click(screen.getByRole('combobox', { name: from }))
    fireEvent.click(await screen.findByRole('option', { name: option }))
  }

  const saved = async (role: string, name: RegExp) => {
    fireEvent.keyDown(screen.getByRole('button', { name: 'Saved' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole(role, { name }))
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
  }

  const cards = () => screen.getAllByRole('button', { name: /lan/ }).filter(node => node.matches('.library-card'))

  fireEvent.change(screen.getByLabelText(/^Search/), { target: { value: 'plan' } })
  await pick('Whose artifacts', 'Mine')
  expect(screen.getByRole('tab', { name: /^Artifacts/ }).textContent).toContain('1')
  expect(cards()).toHaveLength(1)
  await saved('menuitem', /^Save this search/)

  // All shows the whole shelf, and View all keeps that promise.
  fireEvent.click(screen.getByRole('tab', { name: /^All/ }))
  fireEvent.click(await screen.findByRole('button', { name: /^View all/ }))
  await waitFor(() => expect(cards()).toHaveLength(2))
  expect(screen.getByRole('tab', { name: /^Artifacts/ }).textContent).toContain('2')

  // The saved search brings its own choice back, and is the one ticked.
  await pick('Whose artifacts', 'Shared with me')
  await saved('menuitemcheckbox', /plan/)
  await waitFor(() => expect(cards()).toHaveLength(1))
  expect(cards()[0]!.textContent).toContain('Launch plan')
  fireEvent.keyDown(screen.getByRole('button', { name: 'Saved' }), { key: 'Enter' })
  expect((await screen.findByRole('menuitemcheckbox', { name: /plan/ })).getAttribute('data-state')).toBe('checked')
})
