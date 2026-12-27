// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'

import { deferred } from '../test/deferred'

// Which agent is in front after clicks, Retry, a removed connection and late or failed dials, in
// random order, through the REAL gateway store. A click on the agent already in front skips the
// activation; it must still leave the window where activating again would have.

const dials = vi.hoisted(() => [] as { reject: (error: Error) => void; resolve: () => void }[])

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<object>()),
  HermesGateway: class {
    connectionState = 'closed'
    connect = () =>
      new Promise<void>((resolve, reject) => {
        dials.push({
          reject,
          resolve: () => {
            this.connectionState = 'open'
            resolve()
          }
        })
      })
    close = () => {
      this.connectionState = 'closed'
    }
    onEvent = () => () => {}
    onState = () => () => {}
  }
}))

const store = await import('./gateway')
const { $activeGatewayProfile, ensureGatewayAgent } = await import('./profile')
const { $connection, setConnection } = await import('./session')

type Agent = readonly [connectionId: string, profile: string]
type Step = ['click' | 'retry', Agent] | ['fail' | 'open', 'newest' | 'oldest'] | ['lookup', boolean] | ['remove']

const LOCAL: Agent = ['local', 'default']
const HOMELAB: Agent = ['homelab', 'research']
const OFFICE: Agent = ['office', 'research']

const descriptor = ([connectionId, profile]: Agent) =>
  ({
    baseUrl: `https://${connectionId}.invalid`,
    connectionId,
    mode: connectionId === 'local' ? 'local' : 'remote',
    profile,
    registryScoped: true,
    wsUrl: `wss://${connectionId}.invalid/api/ws`
  }) as HermesConnection

let lookups: ReturnType<typeof deferred<HermesConnection>>[] = []

// The store's own clock stands still: a background redial waits a random time, and would take the
// place of the dial a step means to settle.
const turnOver = globalThis.setTimeout

const settle = async () => {
  for (let turn = 0; turn < 4; turn += 1) {
    // A dial awaits this same lazy import before it connects, so it is through once this is.
    await import('./session-states')
    await new Promise(done => turnOver(done, 0))
  }
}

const inFront = () => ({
  connection: store.activeGatewayConnectionId(),
  descriptor: $connection.get()?.connectionId ?? null,
  profile: $activeGatewayProfile.get(),
  route: store.activeGatewayProfileKey()
})

const front = ([connection, profile]: Agent) => ({ connection, descriptor: connection, profile, route: profile })

beforeAll(async () => {
  await import('./session-states')
})

async function reset() {
  store.closeSecondaryGateways()
  dials.length = 0
  lookups = []
  vi.stubGlobal('hermesDesktop', {
    getConnection: () => {
      const lookup = deferred<HermesConnection>()
      lookups.push(lookup)

      return lookup.promise
    },
    getConnectionFor: async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
      descriptor([connectionId, profile])
  })
  store.configureGatewayRegistry({
    onActiveConnectionChanged: setConnection,
    // As the gateway boot hook: look the fallback up, and publish it unless something newer began.
    onActiveConnectionInvalidated: (profile, epoch) => {
      const publish = (connection: HermesConnection | null) =>
        store.gatewayActivationEpoch() === epoch && setConnection(connection)
      $activeGatewayProfile.set(profile)
      window.hermesDesktop!.getConnection(profile).then(publish, () => publish(null))
    },
    onActiveRouteChanged: profile => $activeGatewayProfile.set(profile),
    onEvent: () => {},
    primaryConnection: () => descriptor(LOCAL)
  })
  store.setPrimaryGateway({ connectionState: 'open', request: async () => ({}) } as never, 'default')
  store.setPrimaryGatewayConnectionId('local', 'local')
  await ensureGatewayAgent(...LOCAL)
}

beforeEach(async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  await reset()
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

/** Runs the steps, lets every dial and lookup finish, and reports where the window ended up. */
async function play(steps: Step[], skipsAllowed: boolean) {
  // A commit hook always gets the whole activation, which is what every click did before the skip.
  const options = skipsAllowed ? {} : { beforeActivate: () => true }
  let clicking = 0
  let queued = false

  const finish = (which: 'newest' | 'oldest', opened: boolean) => {
    const dial = which === 'oldest' ? dials.shift() : dials.pop()

    if (opened) {
      dial?.resolve()
    } else {
      dial?.reject(new Error('offline'))
    }
  }

  const answer = (found: boolean) =>
    found ? lookups.shift()?.resolve(descriptor(LOCAL)) : lookups.shift()?.reject(new Error('timed out'))

  for (const [kind, what] of steps) {
    if (kind === 'click') {
      queued ||= clicking > 0
      clicking += 1
      void ensureGatewayAgent(...(what as Agent), options).finally(() => (clicking -= 1))
    } else if (kind === 'retry') {
      // The offline chat's Retry button (connection-status.ts), outside the click mutex.
      void store.ensureGatewayForAgent(...(what as Agent), { wake: true }).catch(() => undefined)
    } else if (kind === 'remove') {
      const active = store.activeGatewayConnectionId()

      if (active && active !== 'local') {
        store.disposeSecondariesForConnection(active)
      }
    } else if (kind === 'lookup') {
      answer(what as boolean)
    } else {
      finish(what as 'newest' | 'oldest', kind === 'open')
    }

    await settle()
  }

  while (dials.length || lookups.length || clicking) {
    finish('oldest', true)
    answer(false)
    await settle()
  }

  return { end: inFront(), queued }
}

function randomSteps(seed: number): Step[] {
  let state = seed * 2654435761

  const pick = <T>(options: readonly T[]): T => {
    state = (Math.imul(state ^ (state >>> 15), 2246822519) + 0x9e3779b9) >>> 0

    return options[(state >>> 8) % options.length]!
  }

  return Array.from({ length: 4 + (seed % 6) }, () => {
    const agent = pick([LOCAL, LOCAL, HOMELAB, OFFICE])
    const which = pick(['oldest', 'newest'] as const)

    return pick<Step>([
      ['click', agent],
      ['click', agent],
      ['retry', pick([HOMELAB, OFFICE])],
      ['open', which],
      ['open', which],
      ['fail', which],
      ['lookup', pick([true, false])],
      ['remove']
    ])
  })
}

describe('which agent ends up in front', () => {
  it('skips the activation for the agent in front, and only while nothing else has begun', async () => {
    const settled = store.gatewayActivationEpoch()
    await ensureGatewayAgent(...LOCAL)
    expect(store.gatewayActivationEpoch()).toBe(settled)

    void store.ensureGatewayForAgent(...HOMELAB)
    await ensureGatewayAgent(...LOCAL)
    expect(store.gatewayActivationEpoch()).toBe(settled + 2)

    await ensureGatewayAgent(...LOCAL)
    expect(store.gatewayActivationEpoch()).toBe(settled + 2)
  })

  it.each([
    ['still names the previous profile', { profile: 'research' }],
    ['has only a legacy scope', { registryScoped: false }],
    ['has no explicit machine id', { connectionId: undefined }]
  ] as const)('resolves the registry descriptor again when it %s', async (_label, stale) => {
    setConnection({ ...descriptor(LOCAL), ...stale })
    const lookup = vi.spyOn(window.hermesDesktop!, 'getConnectionFor')

    await ensureGatewayAgent(...LOCAL)

    expect(lookup).toHaveBeenCalledWith({ connectionId: 'local', profile: 'default' })
    expect($connection.get()).toMatchObject({ connectionId: 'local', profile: 'default', registryScoped: true })
  })

  it.each(['local', 'remote'] as const)('reopens a chat on the same shared %s socket without a swap', async mode => {
    const connectionId = mode === 'local' ? 'local' : 'homelab'
    store.setPrimaryGatewayConnectionId(connectionId, mode)
    const lookup = vi.spyOn(window.hermesDesktop!, 'getConnectionFor').mockImplementation(async route => ({
      ...descriptor([connectionId, route.profile ?? 'default']),
      sharedPrimary: mode === 'local',
      sharedRemote: mode === 'remote'
    }))
    await ensureGatewayAgent(connectionId, 'research')
    expect(store.isActivePrimary()).toBe(true)
    expect(store.activeGatewayProfileKey()).toBe('default')
    expect($connection.get()).toMatchObject({ connectionId, profile: 'research' })
    lookup.mockClear()
    const settled = store.gatewayActivationEpoch()
    const published = $connection.get()

    await ensureGatewayAgent(connectionId, 'research')

    expect(lookup).not.toHaveBeenCalled()
    expect(store.gatewayActivationEpoch()).toBe(settled)
    expect($connection.get()).toBe(published)
  })

  it('keeps the clicked chat when an earlier Retry connects late', async () => {
    const { end } = await play([['retry', HOMELAB], ['click', LOCAL], ['open', 'oldest']], true)

    expect(end).toEqual(front(LOCAL))
  })

  it('keeps the connection when a removed one fails its fallback lookup late', async () => {
    const { end } = await play(
      [['click', HOMELAB], ['open', 'oldest'], ['remove'], ['click', LOCAL], ['lookup', false]],
      true
    )

    expect(end).toEqual(front(LOCAL))
  })

  it.each(Array.from({ length: 8 }, (_, block) => block))('matches a full activation, block %i', async block => {
    for (let seed = block * 25 + 1; seed <= block * 25 + 25; seed += 1) {
      const steps = randomSteps(seed)
      const label = `seed ${seed}: ${JSON.stringify(steps)}`
      const { end, queued } = await play(steps, true)

      // The last choice wins whenever it could connect. A click queued behind another begins later.
      const last = steps.findLastIndex(([kind]) => kind === 'click' || kind === 'retry')

      if (last >= 0 && !queued && !steps.slice(last).some(([kind]) => kind === 'fail' || kind === 'remove')) {
        const [connection, profile] = steps[last]![1] as Agent
        expect(end, label).toMatchObject({ connection, route: profile })
      }

      await reset()
      const full = await play(steps, false)
      expect(end, label).toEqual(full.end)
      await reset()
    }
  })
})
