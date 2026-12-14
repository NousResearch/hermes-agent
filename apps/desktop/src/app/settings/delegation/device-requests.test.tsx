import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $connectionsRegistry } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { ConnectionsRegistrySection } from '../connections-registry'

const path = '/api/delegation/devices'
const revision = 'a'.repeat(40)
const project = { project: 'different-name', root: '/work/checkout', revision }
const incoming = {
  id: 'in',
  direction: 'incoming',
  peer: 'east',
  project: 'repo',
  root: '',
  revision,
  terminal: true,
  status: 'pending',
  connectionId: '',
  expires: Math.floor(Date.now() / 1000) + 600
}
const outgoing = {
  ...incoming,
  id: 'out',
  direction: 'outgoing',
  root: '/chosen',
  connectionId: 'west',
  peer: 'west',
  terminal: false
}
const state = {
  blocked: false,
  devices: [],
  machine: 'here',
  balance: false,
  connections: [{ id: 'west', name: 'West host' }],
  projects: [{ project: 'repo', root: '/same-name', revision: 'b'.repeat(40) }, project],
  suggestion: project,
  requests: [] as (typeof incoming)[]
}
const posts: HermesApiRequest[] = []
const original = window.hermesDesktop

function mount(handler: (request: HermesApiRequest) => unknown) {
  window.hermesDesktop = {
    ...original,
    connections: {
      list: async () => ({
        connections: [
          { id: 'local', kind: 'local', label: 'This device' },
          { id: 'hidden', kind: 'remote', label: 'Not eligible' }
        ],
        primary: 'local',
        version: 2
      })
    },
    selectPaths: async () => ['/chosen'],
    api: async (request: HermesApiRequest) => {
      if (!request.path.startsWith(path)) {
        throw new Error('404: Not Found')
      }
      if (request.method === 'POST') {
        posts.push(request)
      }
      return handler(request)
    }
  } as typeof window.hermesDesktop
  return render(
    <QueryClientProvider client={queryClient}>
      <ConnectionsRegistrySection />
    </QueryClientProvider>
  )
}

beforeEach(() => {
  $shellChoice.set(true)
  $activeGatewayProfile.set('work')
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'work' } as never)
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  queryClient.clear()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $connectionsRegistry.set(null)
  $shellChoice.set(null)
  window.hermesDesktop = original
  posts.length = 0
})

async function poll() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000)
  })
}

it('links only a server-listed machine, verifies a pending request and unlinks without enabling distribution', async () => {
  let requests: (typeof incoming)[] = []
  let approved = false
  mount(({ path: url }) => {
    if (url === path) {
      return { ...state, requests }
    }
    if (url === `${path}/request`) {
      requests = [outgoing]
      return { id: 'out' }
    }
    if (url === `${path}/refresh`) {
      if (!approved) {
        return { status: 'pending' }
      }
      requests = [{ ...outgoing, status: 'linked' }]
      return { status: 'ready' }
    }
    if (url === `${path}/dismiss`) {
      requests = []
      return { removed: true, offline: true }
    }
    throw new Error('Unexpected action')
  })
  const target = await screen.findByRole('combobox', { name: 'Saved machine' })
  expect(target.textContent).toContain('West host')
  expect(screen.getByText(project.root)).toBeTruthy()
  const advanced = screen.getByText('Create invitation').closest('details')
  expect(advanced?.open).toBe(false)
  expect(advanced?.querySelector('summary')?.textContent).toContain('Advanced')
  expect(screen.getByRole('checkbox', { name: /terminal commands/ }).getAttribute('aria-checked')).toBe('false')
  expect(screen.queryByLabelText('Local Git root')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Change' }))
  fireEvent.click(screen.getByRole('button', { name: 'Select folder' }))
  await screen.findByDisplayValue('/chosen')
  fireEvent.click(screen.getByRole('button', { name: 'Request link' }))
  await screen.findByText(/Waiting for approval/)
  expect(posts[0]).toMatchObject({
    path: `${path}/request`,
    connectionId: 'local',
    profile: 'work',
    body: { connectionId: 'west', root: '/chosen', terminal: false }
  })
  approved = true
  await poll()
  await screen.findByText('Link verified')
  expect(posts.at(-1)).toMatchObject({
    path: `${path}/refresh`,
    profile: 'work',
    connectionId: 'local',
    body: { id: 'out' }
  })
  expect(screen.getByRole('switch', { name: 'Automatically distribute tasks' }).getAttribute('aria-checked')).toBe(
    'false'
  )
  await screen.findByRole('button', { name: 'Test link' })
  const verified = posts.length
  await poll()
  expect(posts).toHaveLength(verified)
  fireEvent.click(screen.getByRole('button', { name: 'Unlink' }))
  await screen.findByRole('button', { name: 'Request link' })
  expect((await screen.findByRole('status')).textContent).toContain('Removed here')
  expect(posts.at(-1)).toMatchObject({ path: `${path}/dismiss`, body: { id: 'out' } })
  expect(posts.every(p => p.path !== `${path}/balance`)).toBe(true)
})

it('polls for incoming requests, matches the full Git revision and never grants terminal or reverse access implicitly', async () => {
  let requests: (typeof incoming)[] = []
  mount(({ path: url }) => {
    if (url === path) {
      return { ...state, connections: [], suggestion: state.projects[0], requests }
    }
    if (url === `${path}/approve`) {
      requests = [{ ...incoming, root: '/my-copy', status: 'linked' }]
      return { status: 'linked' }
    }
    throw new Error('Unexpected action')
  })
  await screen.findByRole('switch', { name: 'Automatically distribute tasks' })
  expect(screen.queryByRole('button', { name: 'Request link' })).toBeNull()
  requests = [incoming]
  await poll()
  const approve = (await screen.findByRole('button', { name: 'Approve' })) as HTMLButtonElement
  expect(screen.getByText(project.root)).toBeTruthy()
  expect(screen.queryByText(/No eligible machines/)).toBeNull()
  expect(screen.queryByRole('switch', { name: 'Automatically distribute tasks' })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Change' }))
  expect(approve.disabled).toBe(true)
  expect(screen.getByRole('status').textContent).toContain('east wants to run tasks here')
  fireEvent.change(screen.getByLabelText('Local Git root'), { target: { value: '/my-copy' } })
  fireEvent.click(screen.getByRole('checkbox', { name: /terminal commands/ }))
  expect(approve.disabled).toBe(false)
  fireEvent.click(approve)
  await screen.findByRole('button', { name: 'Unlink' })
  await poll()
  expect(posts).toMatchObject([
    {
      path: `${path}/approve`,
      profile: 'work',
      connectionId: 'local',
      body: { id: 'in', root: '/my-copy', terminal: true }
    }
  ])
  expect(screen.queryByRole('button', { name: 'Test link' })).toBeNull()
  expect(screen.queryByText(/No eligible machines/)).toBeNull()
})

it('offers no mismatched root or escalation, and declines a request independently of the balance setting', async () => {
  $shellChoice.set(false)
  let balance = false
  let requests = [{ ...incoming, terminal: false, revision: 'a'.repeat(39) + '0' }]
  mount(({ path: url }) => {
    if (url === path) {
      return { ...state, connections: [], requests, balance }
    }
    if (url === `${path}/dismiss`) {
      requests = []
      return { removed: true }
    }
    if (url === `${path}/balance`) {
      balance = true
      return { balance }
    }
    throw new Error('Unexpected action')
  })
  const decline = await screen.findByRole('button', { name: 'Decline' })
  expect((screen.getByLabelText('Local Git root') as HTMLInputElement).value).toBe('')
  expect(screen.queryByRole('checkbox', { name: /terminal commands/ })).toBeNull()
  fireEvent.click(decline)
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Decline' })).toBeNull())
  const toggle = screen.getByRole('switch', { name: 'Automatically distribute tasks' })
  fireEvent.click(toggle)
  await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('true'))
  expect(posts).toMatchObject([
    { path: `${path}/dismiss`, body: { id: 'in' } },
    { path: `${path}/balance`, body: { enabled: true } }
  ])
})

it('shows one retry on load failure and discards consent when switching machines', async () => {
  let offline = true
  mount(({ path: url, connectionId }) => {
    if (offline) {
      throw new Error('503: offline')
    }
    if (url === path) {
      return { ...state, machine: connectionId === 'local' ? 'here' : 'remote' }
    }
    throw new Error('checkout')
  })
  const retry = await screen.findByRole('button', { name: /retry/i })
  offline = false
  fireEvent.click(retry)
  fireEvent.click(await screen.findByRole('button', { name: 'Change' }))
  fireEvent.change(await screen.findByLabelText('Local Git root'), { target: { value: '/first-machine' } })
  fireEvent.click(screen.getByRole('checkbox', { name: /terminal commands/ }))
  act(() => {
    $connection.set({ connectionId: 'second', mode: 'remote', profile: 'default' } as never)
    $activeGatewayProfile.set('default')
  })
  await screen.findByText(project.root)
  const terminal = screen.getByRole('checkbox', { name: /terminal commands/ })
  expect(terminal.getAttribute('aria-checked')).toBe('false')
  fireEvent.click(terminal)
  fireEvent.click(screen.getByRole('button', { name: 'Request link' }))
  await screen.findByText(/Enter the absolute path/)
  expect(posts).toMatchObject([
    {
      path: `${path}/request`,
      connectionId: 'second',
      profile: 'default',
      body: { connectionId: 'west', root: project.root, terminal: true }
    }
  ])
})
