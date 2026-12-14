import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'

import { useLinkedDevices } from './linked-devices'

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.restoreAllMocks()
})

function Panel({ connectionId }: { connectionId: string }) {
  const { links, manual } = useLinkedDevices({ connectionId, profile: 'work' })
  return (
    <>
      {links}
      {manual}
    </>
  )
}

const mount = (connectionId: string) => (
  <QueryClientProvider client={queryClient}>
    <Panel connectionId={connectionId} />
  </QueryClientProvider>
)

const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })

it('never carries an offer or a pasted answer across settings owners', async () => {
  const writes: HermesApiRequest[] = []
  let pending = false
  const device = { name: 'east', peer: 'west', url: 'https://west', project: 'repo', root: '/repo', terminal: false }
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.path === '/api/system/stats') {
        return { hostname: 'East.example' }
      }
      if (request.path === '/api/delegation/devices/offer') {
        pending = true
        writes.push(request)
        return { code: 'local-offer' }
      }
      if (request.path === '/api/delegation/devices') {
        return {
          blocked: false,
          suggestion: { root: '/repo', project: 'repo' },
          devices:
            pending && request.connectionId === 'one'
              ? [{ ...device, code: 'local-offer', expires: Date.now() / 1000 + 600, linked: false }]
              : []
        }
      }
      throw new Error('404: Not Found')
    }
  } as typeof window.hermesDesktop
  const { rerender } = render(mount('one'))
  fireEvent.click(await screen.findByRole('button', { name: 'Create invitation' }))
  await screen.findByDisplayValue(device.name)
  change('Other device', device.peer)
  change('Other API server URL', device.url)
  fireEvent.click(screen.getByRole('button', { name: 'Create code' }))
  await screen.findByRole('button', { name: 'Copy invitation' })
  change('Reply code', 'other-offer')
  expect(writes).toMatchObject([{ connectionId: 'one', profile: 'work', body: device }])
  rerender(mount('two'))
  await screen.findByRole('button', { name: 'Create invitation' })
  expect(screen.queryByDisplayValue('other-offer')).toBeNull()
  expect(screen.queryByDisplayValue('local-offer')).toBeNull()
})

it('reviews a pasted invitation locally, requires terminal consent and creates one reply', async () => {
  const writes: HermesApiRequest[] = []
  const expires = Math.floor(Date.now() / 1000) + 600
  const invitation = `H1.spark-0.spark-1.demo.1.${expires}.${'a'.repeat(42)}A`
  const device = {
    name: 'spark-1',
    peer: 'spark-0',
    project: 'demo',
    root: '/mine',
    url: 'https://left',
    terminal: true
  }
  const copy = vi.fn().mockResolvedValue(true)
  window.hermesDesktop = {
    ...window.hermesDesktop,
    writeClipboard: copy,
    api: async (request: HermesApiRequest) => {
      if (request.method === 'POST') {
        writes.push(request)
        return { code: 'reply' }
      }
      if (request.path === '/api/delegation/devices') {
        return {
          blocked: false,
          suggestion: { root: '/suggestion', project: 'local' },
          devices: writes.length ? [{ ...device, linked: true, code: 'reply', expires }] : []
        }
      }
      throw new Error('404: Not Found')
    }
  } as typeof window.hermesDesktop
  render(mount('two'))
  fireEvent.click(await screen.findByRole('button', { name: 'Join with code' }))
  change('Invitation code', 'wrong')
  expect(screen.getByRole('alert')).toBeTruthy()
  change('Invitation code', invitation)
  expect(screen.getByText(/spark-0.*spark-1.*demo/)).toBeTruthy()
  expect(screen.getByDisplayValue('/suggestion')).toBeTruthy()
  expect((screen.getByLabelText('Other API server URL') as HTMLInputElement).value).toBe('')
  change('Other API server URL', device.url)
  change('Local Git root', device.root)
  const submit = screen.getByRole('button', { name: 'Join and create reply' })
  expect((submit as HTMLButtonElement).disabled).toBe(true)
  expect(writes).toEqual([])
  fireEvent.click(screen.getByRole('checkbox', { name: /terminal commands/ }))
  fireEvent.click(submit)
  fireEvent.click(await screen.findByRole('button', { name: 'Copy reply' }))
  await waitFor(() => expect(copy).toHaveBeenCalledWith('reply'))
  expect(writes).toMatchObject([
    { path: '/api/delegation/devices/offer', profile: 'work', connectionId: 'two', body: { ...device, invitation } }
  ])
})

it('only submits a matching reply and automatically verifies the finished link with the same owner', async () => {
  const writes: HermesApiRequest[] = []
  const expires = Math.floor(Date.now() / 1000) + 600
  const code = `H1.east.west.repo.0.${expires}.${'a'.repeat(42)}A`
  const other = `H1.west.east.repo.0.${expires}.${'b'.repeat(42)}A`
  const device = { name: 'east', peer: 'west', url: 'https://west', project: 'repo', root: '/repo', terminal: false }
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.method === 'POST') {
        writes.push(request)
        return { status: 'ready' }
      }
      if (request.path === '/api/delegation/devices') {
        const linked = writes.length > 0

        return { blocked: false, devices: [{ ...device, linked, code, expires: linked ? 0 : expires }] }
      }
      throw new Error('404: Not Found')
    }
  } as typeof window.hermesDesktop
  render(mount('one'))
  const finish = await screen.findByRole('button', { name: 'Finish linking' })
  change('Reply code', other.replace('repo', 'elsewhere'))
  expect((finish as HTMLButtonElement).disabled).toBe(true)
  expect(screen.getByRole('alert')).toBeTruthy()
  change('Reply code', other)
  fireEvent.click(finish)
  await screen.findByText('Link verified')
  expect(screen.queryByRole('button', { name: 'Copy reply' })).toBeNull()
  expect(writes).toMatchObject([
    { path: '/api/delegation/devices/link', connectionId: 'one', profile: 'work', body: { code, other } },
    { path: '/api/delegation/devices/check', connectionId: 'one', profile: 'work', body: { code } }
  ])
})

it('can recover a failed load and still share a reply while the other device is finishing', async () => {
  let unavailable = true
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      if (request.path !== '/api/delegation/devices') {
        throw new Error('404: Not Found')
      }
      if (unavailable) {
        throw new Error('503: Service unavailable')
      }
      return {
        blocked: false,
        devices: [
          {
            name: 'a',
            peer: 'b',
            url: 'https://b',
            project: 'p',
            root: '/p',
            terminal: false,
            code: 'offer',
            linked: true,
            expires: Date.now() / 1000 + 600
          }
        ]
      }
    }
  } as typeof window.hermesDesktop
  render(mount('three'))
  const retry = await screen.findByRole('button', { name: /retry/i })
  unavailable = false
  fireEvent.click(retry)
  await screen.findByRole('button', { name: 'Copy reply' })
  expect(screen.queryByLabelText('Reply code')).toBeNull()
})
