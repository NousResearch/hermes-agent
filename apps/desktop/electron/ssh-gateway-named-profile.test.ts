import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { afterEach, describe, expect, test } from 'vitest'

import { localGatewayDial, nativeGatewayHttpHeaders, registerRemoteGatewayTickets } from './local-gateway'
import { connectSshGateway, sshGatewayConnectionDescriptor } from './ssh-gateway-attach'
import { createChildLineStream } from './ssh-line-channel'
import { managedSshConfig, resolveSharedSshProfileBackend } from './ssh-shared-profile-backend'

// A host whose gateway serves `default` and `work`; `solo` sets `gateway.standalone: true`, so
// only its own gateway (started by `--profile solo gateway attach --start`) serves it.
const HOME = '/home/me/.hermes'
const HOMES: Record<string, string> = { default: HOME, work: `${HOME}/profiles/work`, solo: `${HOME}/profiles/solo` }
const ROSTER = { profiles: [{ name: 'default' }, { name: 'work' }, { name: 'solo' }] }

function endpointFor(profile: string) {
  return {
    // `hermes --profile work gateway attach` names the profile's own home (a served secondary).
    profile_id: HOMES[profile],
    instance_id: profile === 'solo' ? 'gw-solo' : 'gw-main',
    authority_epoch: 1,
    runtime_protocol: 1,
    api_origin: profile === 'solo' ? 'http://127.0.0.1:47002' : 'http://127.0.0.1:47001',
    capabilities: ['session-authority-v1'],
    supervisor: 'none'
  }
}

const profileOf = (command: string) => /--profile (\S+)/.exec(command)?.[1] ?? 'default'

// `tickets --serve` as the host runs it: an `interactive` ticket binds the socket to the home the
// command runs in (whatever `profile` a later frame names), a REST ticket to the profile it names.
function ticketsServe(command: string) {
  const own = profileOf(command)
  const child: any = new EventEmitter()
  child.stdout = new PassThrough()
  child.stderr = new PassThrough()
  child.stdin = new PassThrough()
  child.stdin.setEncoding('utf8')
  child.kill = () => child.emit('close', null)
  child.stdin.on('finish', () => child.emit('close', 0))
  child.stdin.on('data', (chunk: string) => {
    for (const line of chunk.split('\n').filter(Boolean)) {
      const req = JSON.parse(line)
      const home = req.purpose === 'interactive' ? own : (req.profile ?? own)
      const served = own === 'solo' ? home === 'solo' : home !== 'solo'

      const reply = served
        ? { id: req.id, ok: true, ticket: `tk-${req.purpose}@${home}`, expires_in: 60 }
        : { id: req.id, ok: false, error: { code: 'profile_not_served', message: 'the running gateway does not serve this profile' } }

      child.stdout.write(`${JSON.stringify(reply)}\n`)
    }
  })
  setTimeout(() => child.stdout.write(`${JSON.stringify({ type: 'hello', protocol: 1, endpoint: endpointFor(own) })}\n`), 1)

  return createChildLineStream(child)
}

const ssh = {
  exec: async (command: string) =>
    command.includes('--probe')
      ? `${JSON.stringify({ protocol: 1, purposes: ['native-http', 'native-profile-create', 'native-profile-registry', 'interactive'], windows_service_session: false })}\n__HERMES_DESKTOP_EXIT=0\n`
      : `${JSON.stringify({ state: 'ready', endpoint: endpointFor(profileOf(command)) })}\n__HERMES_DESKTOP_EXIT=0\n`,
  openLines: ticketsServe
}

const cleanup: Array<() => Promise<void> | void> = []

afterEach(async () => {
  for (const fn of cleanup.splice(0)) {await fn()}
})

// main.ts::connectSshRemote for one SSH scope: attach as `remoteProfile` and publish the descriptor.
async function attach(remoteProfile: string) {
  const gateway = (await connectSshGateway({ ssh, hermes: 'hermes', profile: remoteProfile, openForward: async port => port + 10_000, cancelForward: async () => undefined }))!
  cleanup.push(registerRemoteGatewayTickets(gateway.baseUrl, gateway.endpoint, gateway.tickets), () => gateway.detach())

  return sshGatewayConnectionDescriptor({ baseUrl: gateway.baseUrl, endpoint: gateway.endpoint, source: 'registry:box', hostLabel: 'me@box', ownershipId: `own-${remoteProfile || 'default'}` })
}

// main.ts::ensureRegistryBackend for `profile` on an SSH source: the shared default backend when
// resolveSharedSshProfileBackend allows it, else the profile's own SSH scope (managedSshConfig).
async function ensureFor(profile: string) {
  const source = { id: 'box', kind: 'ssh' as const }

  const shared = await resolveSharedSshProfileBackend(source, profile, {
    ensureDefault: () => attach(''),
    listProfiles: async () => ROSTER
  })

  return shared ?? attach(managedSshConfig({ ...source, host: 'box' } as any, profile).remoteProfile)
}

describe('a named profile on an attached SSH host', () => {
  test("its socket is bound to that profile's home, not the default profile's", async () => {
    const descriptor = await ensureFor('work')
    let ticket = ''

    await localGatewayDial({ ensure: async () => descriptor, forget: () => undefined, launchHome: '/local', profile: 'work',
      prepare: (_baseUrl, minted) => (ticket = minted) })

    // The gateway binds a socket to the ticket's home and answers every frame without a
    // `profile` (session.active_list, session.info, setup.status) for that home.
    expect(ticket).toBe('tk-interactive@work')
  })

  test("a standalone profile is served by its own gateway, not refused by the default's", async () => {
    const descriptor = await ensureFor('solo')

    await expect(nativeGatewayHttpHeaders(descriptor, `${descriptor.baseUrl}/api/sessions?profile=solo`)).resolves.toMatchObject({
      'X-Hermes-Gateway-Ticket': 'tk-native-http@solo'
    })
  })
})

describe('a host gateway that advertises served_profiles and interactive_profile_routing', () => {
  function routingSsh() {
    const attaches: string[] = []
    const openLinesCalls: string[] = []

    return {
      attaches,
      openLinesCalls,
      exec: async (command: string) => {
        if (command.includes('--probe')) {
          return `${JSON.stringify({ protocol: 1, purposes: ['native-http', 'native-profile-create', 'native-profile-registry', 'interactive'], windows_service_session: false })}\n__HERMES_DESKTOP_EXIT=0\n`
        }

        attaches.push(profileOf(command))

        return `${JSON.stringify({ state: 'ready', endpoint: endpointFor(profileOf(command)) })}\n__HERMES_DESKTOP_EXIT=0\n`
      },
      openLines: (command: string) => {
        openLinesCalls.push(command)
        const own = profileOf(command)
        const child: any = new EventEmitter()
        child.stdout = new PassThrough()
        child.stderr = new PassThrough()
        child.stdin = new PassThrough()
        child.stdin.setEncoding('utf8')
        child.kill = () => child.emit('close', null)
        child.stdin.on('finish', () => child.emit('close', 0))
        child.stdin.on('data', (chunk: string) => {
          for (const line of chunk.split('\n').filter(Boolean)) {
            const req = JSON.parse(line)
            const home = req.profile ?? own
            const served = own === 'solo' ? home === 'solo' : home !== 'solo'

            const reply = served
              ? { id: req.id, ok: true, ticket: `tk-${req.purpose}@${home}`, expires_in: 60 }
              : { id: req.id, ok: false, error: { code: 'profile_not_served', message: 'the running gateway does not serve this profile' } }

            child.stdout.write(`${JSON.stringify(reply)}\n`)
          }
        })
        const servedProfiles = own === 'solo' ? ['solo'] : ['default', 'work']

        setTimeout(() => {
          child.stdout.write(
            `${JSON.stringify({
              type: 'hello',
              protocol: 1,
              interactive_profile_routing: true,
              served_profiles: servedProfiles,
              endpoint: endpointFor(own)
            })}\n`
          )
        }, 1)

        return createChildLineStream(child)
      }
    }
  }

  async function ensureWith(host: ReturnType<typeof routingSsh>, defaultCache: { value: any }, profile: string) {
    const source = { id: 'box', kind: 'ssh' as const }

    const attachHost = async (remoteProfile: string) => {
      const gateway = (await connectSshGateway({
        ssh: host,
        hermes: 'hermes',
        profile: remoteProfile,
        openForward: async port => port + 10_000,
        cancelForward: async () => undefined
      }))!

      cleanup.push(registerRemoteGatewayTickets(gateway.baseUrl, gateway.endpoint, gateway.tickets), () => gateway.detach())

      return sshGatewayConnectionDescriptor({
        baseUrl: gateway.baseUrl,
        endpoint: gateway.endpoint,
        source: 'registry:box',
        hostLabel: 'me@box',
        ownershipId: `own-${remoteProfile || 'default'}`
      })
    }

    const shared = await resolveSharedSshProfileBackend(source, profile, {
      ensureDefault: async () => (defaultCache.value ??= await attachHost('')),
      listProfiles: async () => ROSTER
    })

    return shared ?? attachHost(managedSshConfig({ ...source, host: 'box' } as any, profile).remoteProfile)
  }

  test('a served profile shares the single default attachment and still mints a profile-bound interactive ticket', async () => {
    const host = routingSsh()
    const defaultCache = { value: null as any }
    const descriptor = await ensureWith(host, defaultCache, 'work')

    expect(descriptor).toMatchObject({ profile: 'work', sharedRemote: true, connectionId: 'box' })
    expect(host.attaches).toEqual(['default'])
    expect(host.openLinesCalls).toHaveLength(1)

    let ticket = ''

    await localGatewayDial({
      ensure: async () => descriptor,
      forget: () => undefined,
      launchHome: '/local',
      profile: 'work',
      prepare: (_baseUrl, minted) => (ticket = minted)
    })

    expect(ticket).toBe('tk-interactive@work')
  })

  test('a standalone profile not in served_profiles still uses its own attach', async () => {
    const host = routingSsh()
    const defaultCache = { value: null as any }
    const descriptor = await ensureWith(host, defaultCache, 'solo')

    expect(descriptor.gatewayEndpoint?.instance_id).toBe('gw-solo')
    expect(host.attaches).toEqual(['default', 'solo'])

    await expect(nativeGatewayHttpHeaders(descriptor, `${descriptor.baseUrl}/api/sessions?profile=solo`)).resolves.toMatchObject({
      'X-Hermes-Gateway-Ticket': 'tk-native-http@solo'
    })
  })
})
