// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { LightPortalConnect } from './light-portal-connect'

function setup() {
  const cloud = {
    status: vi.fn().mockResolvedValue({ signedIn: false }),
    login: vi.fn().mockResolvedValue({ ok: true, signedIn: true }),
    loginUrl: vi.fn().mockResolvedValue({ url: 'https://portal.example.invalid/sign-in' }),
    logout: vi.fn().mockResolvedValue({ ok: true, signedIn: false }),
    discover: vi.fn().mockResolvedValue({ agents: [] }),
    agentSignIn: vi.fn().mockImplementation(async (baseUrl: string) => ({ connected: true, baseUrl })),
    cancelLogin: vi.fn().mockResolvedValue({ cancelled: true })
  }
  const desktop = { remoteOnlyBackend: true, cloud, applyConnectionConfig: vi.fn() }
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: desktop })
  render(<LightPortalConnect />)

  return { cloud, desktop }
}

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('choosing agents after setup', () => {
  it('opens only the selected agents, in selection order', async () => {
    const { desktop, cloud } = setup()
    const agent = (name: string) => ({
      id: `id-${name}`,
      name,
      dashboardUrl: `https://${name}.example`,
      status: 'running',
      dashboardGatewayState: 'active'
    })
    cloud.discover.mockResolvedValue({
      agents: [
        agent('one'),
        agent('two'),
        agent('three'),
        { ...agent('four'), status: 'stopped' },
        { ...agent('five'), dashboardUrl: null }
      ],
      org: { id: 'org-1', name: 'Research' }
    })
    fireEvent.click(screen.getByText('Sign in with Nous Portal'))
    expect(await screen.findByText('Research')).toBeTruthy()
    expect(cloud.login).toHaveBeenCalledOnce()
    expect(cloud.agentSignIn).not.toHaveBeenCalled()
    expect(screen.getByRole('checkbox', { name: /four/ }).hasAttribute('disabled')).toBe(true)
    expect(screen.getByRole('checkbox', { name: /five/ }).hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('checkbox', { name: /three/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /one/ }))
    desktop.applyConnectionConfig.mockRejectedValueOnce(new Error('offline'))
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Could not connect to that agent')
    expect(cloud.agentSignIn.mock.calls).toEqual([
      ['https://three.example', 'id-three'],
      ['https://one.example', 'id-one']
    ])
    expect(desktop.applyConnectionConfig).toHaveBeenCalledWith({
      mode: 'cloud',
      remoteUrl: 'https://three.example',
      remoteAuthMode: 'oauth',
      cloudOrg: 'org-1',
      cloudName: 'three',
      cloudSelection: [agent('three'), agent('one')]
    })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    await waitFor(() => expect(desktop.applyConnectionConfig).toHaveBeenCalledTimes(2))
  })

  it('identifies a failed Portal pick and offers recovery without printing provider errors', async () => {
    const { desktop, cloud } = setup()
    const agents = ['first', 'second'].map(id => ({
      id,
      name: 'Research',
      dashboardUrl: `https://${id}.example`,
      status: 'running',
      dashboardGatewayState: 'active'
    }))
    cloud.discover.mockResolvedValue({ agents })
    fireEvent.click(screen.getByText('Sign in with Nous Portal'))
    fireEvent.click(await screen.findByRole('checkbox', { name: /second/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /first/ }))
    cloud.agentSignIn
      .mockResolvedValueOnce({ connected: true, baseUrl: agents[1].dashboardUrl })
      .mockRejectedValueOnce(new Error('private provider detail'))
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveProperty(
      'textContent',
      'Research · first: Could not connect to that agent. Refresh agent list'
    )
    expect(desktop.applyConnectionConfig).not.toHaveBeenCalled()

    desktop.applyConnectionConfig.mockResolvedValueOnce({ failedPick: 0 })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveProperty(
      'textContent',
      'Research · second: Could not connect to that agent. Refresh agent list'
    )
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    expect(await screen.findByRole('checkbox', { name: /first/ })).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByRole('button', { name: 'Connect' }).hasAttribute('disabled')).toBe(true)
  })

  it('keeps selection order across searches and clears the filter when changing teams', async () => {
    const { desktop, cloud } = setup()
    const agents = Array.from({ length: 11 }, (_, i) => ({
      id: `id-${i}`,
      name: `Agent ${i}`,
      dashboardUrl: `https://a${i}.example`,
      status: 'running',
      dashboardGatewayState: 'active'
    }))
    cloud.discover.mockResolvedValue({ agents, org: { name: 'Lab' } })
    fireEvent.click(screen.getByText('Sign in with Nous Portal'))
    const search = await screen.findByRole('searchbox', { name: 'Search agents' })
    fireEvent.click(screen.getByRole('checkbox', { name: /Agent 8/ }))
    fireEvent.change(search, { target: { value: 'not in this team' } })
    expect(screen.getByText('No agents match your search.')).toBeTruthy()
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.change(search, { target: { value: 'AGENT 2' } })
    expect(screen.getAllByRole('checkbox')).toHaveLength(1)
    fireEvent.click(screen.getByRole('checkbox', { name: /Agent 2/ }))
    expect(screen.getByText('2 selected')).toBeTruthy()
    desktop.applyConnectionConfig.mockRejectedValueOnce(new Error('offline'))
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    await screen.findByRole('alert')
    expect(desktop.applyConnectionConfig).toHaveBeenCalledWith(
      expect.objectContaining({ cloudSelection: [agents[8], agents[2]] })
    )
    fireEvent.keyDown(screen.getByRole('button', { name: 'Lab' }), { key: 'ArrowDown' })
    expect(screen.queryByText('Sign out')).toBeNull()
    cloud.discover.mockResolvedValue({ agents, org: { name: 'Field' } })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Sign in to another account' }))
    await screen.findByText('Field')
    expect(screen.getByRole('searchbox')).toHaveProperty('value', '')
    expect(screen.getByText('0 selected')).toBeTruthy()
    cloud.discover.mockResolvedValue({ agents: agents.slice(0, 10), org: { name: 'Field' } })
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    await screen.findByText('Field')
    expect(screen.queryByRole('searchbox')).toBeNull()
    expect(screen.getAllByRole('checkbox')).toHaveLength(10)
    expect(cloud.logout).not.toHaveBeenCalled()
  })

  it('labels a sleeping agent and still lets it be picked, because connecting wakes it', async () => {
    const { cloud } = setup()
    cloud.discover.mockResolvedValue({
      agents: [
        {
          id: 'a',
          name: 'Atlas',
          dashboardUrl: 'https://a.example',
          status: 'RUNNING',
          dashboardGatewayState: 'active',
          isSleeping: true
        }
      ]
    })
    fireEvent.click(screen.getByText('Sign in with Nous Portal'))
    const row = await screen.findByRole('checkbox', { name: /Atlas.*Asleep|Atlas.*Sleeping/ })
    expect(row.hasAttribute('disabled')).toBe(false)
  })
})
