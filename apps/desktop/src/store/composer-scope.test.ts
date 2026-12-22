// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/store/notifications', () => ({ dismissNotification: vi.fn(), notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  // The composer effect of a landed activation; the dial itself is out of scope here.
  ensureGatewayAgent: vi.fn(async (connection: string, target: string) => {
    ;(await import('@/store/session')).setComposerSelectionOwner(connection, target)
  })
}))

const KEY = 'hermes.desktop.composer'

function save(scope: string, model: string, source: 'default' | 'manual') {
  window.localStorage.setItem(`${KEY}.model${scope}`, model)
  window.localStorage.setItem(`${KEY}.provider${scope}`, 'p')
  window.localStorage.setItem(`${KEY}.model-source${scope}`, source)
}

/** A new window on this device: every store re-evaluates over the same localStorage. */
async function openWindow(profile = 'default', registryScoped = false) {
  vi.resetModules()
  const session = await import('@/store/session')
  const gateway = await import('@/store/gateway')
  const profiles = await import('@/store/profile')
  const { pickComposerEffort } = await import('@/store/composer-effort')
  const { desktopSessionCreateParams } = await import('@/app/session/hooks/use-session-actions/session-create-request')
  const descriptor = { baseUrl: '', connectionId: 'local', mode: 'local', profile, registryScoped } as never

  const reconnect = () => {
    gateway.setPrimaryGatewayConnection(descriptor, profile)
    profiles.$activeGatewayProfile.set(profile)
    session.setConnection(descriptor)
  }

  reconnect()

  return {
    newChat: async (target = profile) => {
      const { model } = await desktopSessionCreateParams('', { connectionId: 'local', profile: target })
      session.restoreComposerModelSelection()

      return model
    },
    newChatEffort: async () => {
      const { reasoning_effort } = await desktopSessionCreateParams('', { connectionId: 'local', profile })
      session.restoreComposerModelSelection()

      return reasoning_effort
    },
    pick: (model: string) => {
      session.setCurrentModel(model)
      session.setCurrentProvider('p')
      session.markComposerSelectionManual()
    },
    pickEffort: (effort: string) => {
      session.markComposerSelectionManual()
      pickComposerEffort(session.$currentModel.get(), effort)
      session.setCurrentReasoningEffort(effort)
    },
    pill: () => session.$currentModel.get(),
    pillEffort: () => session.$currentReasoningEffort.get(),
    reconnect
  }
}

beforeEach(() => window.localStorage.clear())
afterEach(() => window.localStorage.clear())

describe('one local agent has one saved model pick (#176120)', () => {
  it.each(['default', 'work'])('new chats of "%s" send what the button shows, and later ones the latest pick', async profile => {
    const first = await openWindow(profile)
    first.pick('old')
    expect(await first.newChat()).toBe('old')

    const second = await openWindow(profile)
    second.pick('new')

    // The first window's draft was open before that pick: it sends what it shows, and the next one catches up.
    expect([first.pill(), await first.newChat()]).toEqual(['old', 'old'])
    expect([first.pill(), await first.newChat()]).toEqual(['new', 'new'])

    const third = await openWindow(profile)
    expect([third.pill(), await third.newChat(), await third.newChat()]).toEqual(['new', 'new', 'new'])

    // A gateway restart republishes the primary descriptor.
    third.reconnect()
    expect([third.pill(), await third.newChat()]).toEqual(['new', 'new'])
    expect(await third.newChat('other')).toBeUndefined()
  })

  // Older builds left the two stores disagreeing, and never said whose the bare one was.
  it.each([
    { agent: 'default', registry: { default: ['registry', 'default'] }, sends: undefined },
    { agent: 'default', registry: { default: ['registry', 'manual'] }, sends: 'registry' },
    { agent: 'default', registry: { default: ['bare', 'default'] }, sends: 'bare' },
    { agent: 'default', registry: {}, sends: 'bare' },
    { agent: 'work', registry: {}, sends: 'bare' },
    { agent: 'default', registry: { work: ['registry', 'default'] }, sends: undefined },
    { agent: 'default', registry: {}, registryScoped: true, sends: undefined }
  ] as const)('on upgrade, %o', async ({ agent, registry, sends, ...route }) => {
    save('', 'bare', 'manual')

    for (const [profile, [model, source]] of Object.entries(registry)) {
      save(`.registry.local.${profile}`, model, source)
    }

    const upgraded = await openWindow(agent, 'registryScoped' in route)
    expect([await upgraded.newChat(), await upgraded.newChat()]).toEqual([sends, sends])
    expect(await upgraded.newChat('other')).toBeUndefined()
    expect(await (await openWindow(agent)).newChat()).toBe('registryScoped' in route ? 'bare' : sends)
  })
})

it.each(['default', 'work'])('a draft of "%s" sends the reasoning level it shows (#168891)', async profile => {
  const first = await openWindow(profile)
  first.pick('m')
  expect([first.pillEffort(), await first.newChatEffort()]).toEqual(['', undefined])
  first.pickEffort('low')

  const second = await openWindow(profile)
  second.pickEffort('high')

  expect([first.pillEffort(), await first.newChatEffort()]).toEqual(['low', 'low'])
  expect([first.pillEffort(), await first.newChatEffort()]).toEqual(['high', 'high'])

  // Another model has no chosen level of its own.
  first.pick('other')
  expect(await first.newChatEffort()).toBeUndefined()
})
