import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $opening, $openingProfile, noteOpening } from '@/app/gateway/hooks/follow-saved-gateways'
import { LightWelcome } from '@/components/remote-setup/light-welcome'
import { $localAgent, $localAgentUnopened, _resetLocalAgentForTests } from '@/store/local-agent'
import { reloadWithoutLaunchRoute, restartOnConnection } from '@/store/windows'
import { fakeLocalAgent, MEGABYTE } from '@/test/fake-local-agent'

import { LocalAgentCard } from './local-agent-card'
import { LocalAgentRecovery } from './local-agent-recovery'

const win = vi.hoisted(() => ({ main: true }))
vi.mock(import('@/store/windows'), async importOriginal => ({
  ...(await importOriginal()),
  isMainWindow: () => win.main,
  reloadWithoutLaunchRoute: vi.fn(),
  restartOnConnection: vi.fn()
}))

afterEach(() => {
  cleanup()
  _resetLocalAgentForTests()
  win.main = true
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
const settle = () => act(() => new Promise(resolve => setTimeout(resolve, 0)))

it('installs, follows the download with no card shown, and ends ready', async () => {
  const agent = fakeLocalAgent()
  const onOpen = vi.fn()
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  const card = <LocalAgentCard onOpen={onOpen} surface="settings" />
  const first = render(card)

  expect(await screen.findByText(/750 MB download, about 2.5 GB on disk/)).toBeTruthy()
  click('Install')
  await screen.findByText('Downloading Hermes')
  act(() => agent.emit({ received: 300 * MEGABYTE }))
  expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('40')
  expect(screen.getByText('300 MB of 750 MB')).toBeTruthy()

  first.unmount()
  agent.emit({ status: 'installing' })
  expect($localAgent.get()?.status).toBe('installing')
  render(
    <>
      {card}
      {card}
    </>
  )
  expect(screen.getAllByRole('progressbar')[0].hasAttribute('aria-valuenow')).toBe(false)
  expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull()

  act(() => agent.emit({ status: 'ready' }))
  expect(screen.getAllByText('This computer is ready')).toHaveLength(2)
  expect(agent.bridge.onChanged).toHaveBeenCalledOnce()
  fireEvent.click(screen.getAllByRole('button', { name: 'Open' })[0])
  expect(onOpen).toHaveBeenCalledOnce()

  fireEvent.click((await screen.findAllByRole('switch', { name: 'Start at login' }))[0])
  expect(agent.bridge.setAutostart).toHaveBeenCalledWith(true)
})

it('keeps a newer event over a late reply and explains a failed download', async () => {
  const agent = fakeLocalAgent()
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentCard surface="settings" />)
  await screen.findByRole('button', { name: 'Install' })
  const stale = { ...$localAgent.get()!, status: 'downloading' as const }
  agent.bridge.act.mockImplementationOnce(async () => {
    agent.emit({ detail: 'ECONNRESET', error: 'network', status: 'available' })

    return stale
  })

  click('Install')
  expect((await screen.findByRole('alert')).textContent).toBe(
    'The download stopped. Check your connection and try again.'
  )
  await settle()
  expect(screen.getByRole('button', { name: 'Install' })).toBeTruthy()
})

it('offers a retry instead of an install while the sizes are unknown', async () => {
  const agent = fakeLocalAgent({ error: 'network', installedSize: null, size: null })
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentCard surface="settings" />)
  await screen.findByRole('button', { name: 'Retry' })
  expect(screen.queryByRole('button', { name: 'Install' })).toBeNull()

  agent.replies.state = { installedSize: 2560 * MEGABYTE, size: 750 * MEGABYTE }
  click('Retry')
  expect(await screen.findByText(/750 MB download, about 2.5 GB on disk/)).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Install' })).toBeTruthy()
  expect(agent.calls('install')).toBe(0)
})

it('asks again when shown later, so an agent published since is offered', async () => {
  const agent = fakeLocalAgent({ status: 'unavailable' })
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentCard surface="settings" />)
  await settle()
  cleanup()

  agent.replies.state = { status: 'available' }
  render(<LocalAgentCard surface="settings" />)
  expect(await screen.findByText(/750 MB download, about 2.5 GB on disk/)).toBeTruthy()
})

it('removes only after confirmation and reports a refusal', async () => {
  const agent = fakeLocalAgent({ status: 'ready' }, { remove: { error: 'busy', status: 'ready' } })
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentCard surface="settings" />)

  fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))
  expect(screen.getByText('Remove Hermes from this computer?')).toBeTruthy()
  click('Keep')
  expect(agent.calls('remove')).toBe(0)

  click('Remove')
  click('Remove')
  expect((await screen.findByRole('alert')).textContent).toMatch(/still working/)
  expect(agent.calls('remove')).toBe(1)

  agent.replies.remove = { status: 'available' }
  await settle()
  click('Remove')
  click('Remove')
  expect(await screen.findByRole('button', { name: 'Install' })).toBeTruthy()
})

it('only disconnects a borrowed install and leaves its login start alone', async () => {
  const agent = fakeLocalAgent({ borrowed: true, status: 'ready' })
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentCard surface="settings" />)

  fireEvent.click(await screen.findByRole('button', { name: 'Disconnect' }))
  expect(screen.getByText(/stays installed on this computer/)).toBeTruthy()
  expect(screen.queryByRole('switch')).toBeNull()
  expect(agent.bridge.autostart).not.toHaveBeenCalled()
})

function welcome(agent?: ReturnType<typeof fakeLocalAgent>) {
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { localAgent: agent?.bridge, openExternal, remoteOnlyBackend: true })
  render(<LightWelcome />)

  return openExternal
}

const chooseLocal = () => click('Run Hermes on this computer')

it.each([
  ['without the bridge', undefined],
  ['with nothing to download', { status: 'unavailable' as const }]
])('welcome keeps the website link %s', async (_name, initial) => {
  const openExternal = welcome(initial && fakeLocalAgent(initial))
  await settle()
  chooseLocal()
  expect(openExternal).toHaveBeenCalledWith('https://hermesagent.com/desktop')
})

it.each([true, false])('welcome starts the agent once its install is ready (main window: %s)', async main => {
  win.main = main
  const agent = fakeLocalAgent()
  const openExternal = welcome(agent)
  chooseLocal()

  fireEvent.click(await screen.findByRole('button', { name: 'Install' }))
  await screen.findByText('Downloading Hermes')
  expect(screen.queryByText(/keep chatting|Remote agents start|Create a Nous account/)).toBeNull()
  expect(agent.calls('start')).toBe(0)

  act(() => agent.emit({ status: 'ready' }))
  act(() => agent.emit({ version: '1.0' }))
  await settle()
  expect(agent.calls('start')).toBe(1)
  expect(reloadWithoutLaunchRoute).toHaveBeenCalledTimes(main ? 0 : 1)
  expect(openExternal).not.toHaveBeenCalled()
})

it('welcome waits for Open when the user went back during the download', async () => {
  const agent = fakeLocalAgent()
  welcome(agent)
  chooseLocal()
  fireEvent.click(await screen.findByRole('button', { name: 'Install' }))
  await screen.findByText('Downloading Hermes')
  click('Back')

  act(() => agent.emit({ status: 'ready' }))
  await settle()
  chooseLocal()
  await settle()
  expect(agent.calls('start')).toBe(0)

  click('Open')
  await waitFor(() => expect(agent.calls('start')).toBe(1))
})

it('recovery retries after a repair succeeds, not when it fails', async () => {
  const agent = fakeLocalAgent({ status: 'damaged' })
  const onRecovered = vi.fn()
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentRecovery onRecovered={onRecovered} />)

  fireEvent.click(await screen.findByRole('button', { name: 'Repair' }))
  await screen.findByText('Downloading Hermes')
  act(() => agent.emit({ error: 'space', status: 'damaged' }))
  await settle()
  expect(onRecovered).not.toHaveBeenCalled()

  click('Repair')
  await screen.findByText('Downloading Hermes')
  cleanup()
  render(<LocalAgentRecovery onRecovered={onRecovered} />)
  await screen.findByText('Downloading Hermes')
  act(() => agent.emit({ status: 'ready' }))
  expect(onRecovered).toHaveBeenCalledOnce()
})

it('recovery offers nothing when no agent is installed', async () => {
  vi.stubGlobal('hermesDesktop', { localAgent: fakeLocalAgent().bridge })
  const { container } = render(<LocalAgentRecovery onRecovered={vi.fn()} />)
  await settle()
  expect(container.innerHTML).toBe('')
})

it('recovery repairs an agent that looks intact, and retries only once it was replaced', async () => {
  const agent = fakeLocalAgent({ status: 'ready' }, { cancel: { status: 'ready' } })
  const onRecovered = vi.fn()
  vi.stubGlobal('hermesDesktop', { getConnectionTarget: async () => 'local', localAgent: agent.bridge })
  render(<LocalAgentRecovery onRecovered={onRecovered} />)

  fireEvent.click(await screen.findByRole('button', { name: 'Repair' }))
  await screen.findByText('Downloading Hermes')
  click('Cancel')
  await screen.findByRole('button', { name: 'Repair' })
  await settle()
  expect(onRecovered).not.toHaveBeenCalled()
  expect(screen.queryByRole('button', { name: 'Open' })).toBeNull()

  click('Repair')
  await screen.findByText('Downloading Hermes')
  act(() => agent.emit({ status: 'installing' }))
  act(() => agent.emit({ status: 'ready' }))
  expect(onRecovered).toHaveBeenCalledOnce()
})

it('recovery from an unreachable remote opens the local agent instead', async () => {
  vi.stubGlobal('hermesDesktop', {
    getConnectionTarget: async () => 'lab',
    localAgent: fakeLocalAgent({ status: 'ready' }).bridge
  })
  render(<LocalAgentRecovery onRecovered={vi.fn()} />)

  fireEvent.click(await screen.findByRole('button', { name: 'Open' }))
  expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('local')
  expect(screen.queryByRole('button', { name: 'Repair' })).toBeNull()
})

it('keeps offering to repair an agent that could not be opened until it is replaced', async () => {
  const agent = fakeLocalAgent({ status: 'ready' }, { cancel: { status: 'ready' } })
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentCard onOpen={vi.fn()} surface="settings" />)
  await screen.findByRole('button', { name: 'Open' })
  act(() => $localAgentUnopened.set(true))

  click('Repair')
  await screen.findByText('Downloading Hermes')
  click('Cancel')
  await screen.findByRole('button', { name: 'Repair' })
  await settle()

  act(() => agent.emit({ status: 'installing' }))
  act(() => agent.emit({ error: 'failed', status: 'ready' }))
  act(() => agent.emit({ status: 'removing' }))
  act(() => agent.emit({ error: 'busy', status: 'ready' }))
  await settle()

  click('Repair')
  await screen.findByText('Downloading Hermes')
  act(() => agent.emit({ status: 'installing' }))
  act(() => agent.emit({ status: 'ready' }))
  await screen.findByText('This computer is ready')
  expect(screen.queryByRole('button', { name: 'Repair' })).toBeNull()
})

it('offers Retry when start at login cannot be read, and follows changes from other windows', async () => {
  const agent = fakeLocalAgent({ status: 'ready' })
  agent.bridge.autostart.mockRejectedValueOnce(new Error('timed out'))
  let changed: (status: object) => void = () => undefined
  const gatewayService = { onChanged: (listener: typeof changed) => ((changed = listener), () => undefined) }
  vi.stubGlobal('hermesDesktop', { gatewayService, localAgent: agent.bridge })
  render(<LocalAgentCard surface="settings" />)

  fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))
  const toggle = await screen.findByRole('switch')
  expect(toggle.getAttribute('aria-checked')).toBe('false')
  act(() => changed({ available: true, enabled: true, managed: false }))
  expect(toggle.getAttribute('aria-checked')).toBe('true')
})

it('recovery keeps asking whether to remove when the failure screen is drawn again', async () => {
  const agent = fakeLocalAgent({ status: 'damaged' })
  vi.stubGlobal('hermesDesktop', { localAgent: agent.bridge })
  render(<LocalAgentRecovery onRecovered={vi.fn()} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))
  cleanup()
  render(<LocalAgentRecovery onRecovered={vi.fn()} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))
  await settle()
  expect(agent.calls('remove')).toBe(1)
})

it.each(['local', null])('recovery treats a profile routed elsewhere as remote (target %s)', async target => {
  vi.stubGlobal('hermesDesktop', {
    getConnectionConfig: async (profile?: string) =>
      profile === 'work' ? { mode: 'remote', remoteUrl: 'https://work.example' } : { mode: 'local' },
    getConnectionTarget: async () => target,
    localAgent: fakeLocalAgent({ status: 'ready' }).bridge,
    remoteOnlyBackend: true
  })
  noteOpening({ connectionId: target, profile: 'work' })

  try {
    render(<LocalAgentRecovery onRecovered={vi.fn()} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Open' }))
    expect(restartOnConnection).toHaveBeenCalledExactlyOnceWith('local')
    expect(screen.queryByRole('button', { name: 'Repair' })).toBeNull()
  } finally {
    noteOpening({ connectionId: 'x' })
    $opening.set(null)
    $openingProfile.set(null)
  }
})

it('recovery follows the route Electron recorded for a local startup default', async () => {
  vi.stubGlobal('hermesDesktop', {
    getConnectionTarget: async (profile?: null | string) => (profile ? 'lab' : 'local'),
    localAgent: fakeLocalAgent({ status: 'ready' }).bridge,
    remoteOnlyBackend: true
  })
  $openingProfile.set('work')

  try {
    render(<LocalAgentRecovery onRecovered={vi.fn()} />)
    expect(await screen.findByRole('button', { name: 'Repair' })).toBeTruthy()
  } finally {
    $openingProfile.set(null)
  }
})
