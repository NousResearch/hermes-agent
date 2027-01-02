import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { afterEach, describe, expect, test, vi } from 'vitest'

import { BACKEND_BOOT_WAIT_TIMEOUT_MS, SOURCE_SWITCH_DIAL_TIMEOUT_MS } from '../../shared/src/desktop-wait-budgets'

import { DEFAULT_BACKEND_READY_TIMEOUT_MS } from './backend-health'
import { teardownSshState } from './connection-apply'
import { sshGatewayAttachEnabled } from './feature-flags'
import {
  type GatewayEndpoint,
  localGatewayDial,
  nativeGatewayHttpHeaders,
  nativeGrantPurpose,
  registerRemoteGatewayTickets,
  remoteTicketProfile
} from './local-gateway'
import {
  allowSshGatewayStart,
  ATTACH_FOLLOW_UP_RESERVE_MS,
  ATTACH_TIMEOUT_MS,
  attachCommand,
  attachSshGateway,
  connectSshGateway,
  createSshGatewayTickets,
  discardDeadSshState,
  parseTicketsProbe,
  PROBE_ATTEMPTS,
  PROBE_LOCAL_MARGIN_MS,
  PROBE_REMOTE_MARGIN_MS,
  PROBE_TIMEOUT_MS,
  probeAttemptBoundMs,
  probeCommand,
  probeSshGateway,
  releaseSshGatewayState,
  REQUIRED_TICKET_PURPOSES,
  SERVICE_SESSION_NOT_RUNNING,
  SSH_GATEWAY_ATTACH_OPT_OUT,
  SSH_GATEWAY_CONNECT_DEADLINE_MS,
  SSH_GATEWAY_CONNECT_HEADROOM_MS,
  sshGatewayConnectionDescriptor,
  ticketsServeCommand,
  withSshGatewayAttachKind
} from './ssh-gateway-attach'
import { createChildLineStream } from './ssh-line-channel'

const ENDPOINT = {
  profile_id: '/home/me/.hermes',
  instance_id: 'gw-1',
  authority_epoch: 1,
  runtime_protocol: 1,
  api_origin: 'http://127.0.0.1:47001',
  capabilities: ['session-authority-v1'],
  supervisor: 'none'
}

const PROBE = JSON.stringify({
  protocol: 1,
  purposes: ['native-http', 'native-profile-create', 'native-profile-registry', 'interactive'],
  windows_service_session: false
})

function attachReply(payload: object, code = 0) {
  return `${JSON.stringify(payload)}\n__HERMES_DESKTOP_EXIT=${code}\n`
}

// A fake `tickets --serve`: hello naming `instance`, then a ticket per request (recorded).
function ticketsServe(instance = 'gw-1', requests: any[] = []) {
  const child: any = new EventEmitter()
  child.stdout = new PassThrough()
  child.stderr = new PassThrough()
  child.stdin = new PassThrough()
  child.stdin.setEncoding('utf8')
  child.kill = vi.fn(() => child.emit('close', null))
  child.stdin.on('finish', () => child.emit('close', 0))
  child.stdin.on('data', (chunk: string) => {
    for (const line of chunk.split('\n').filter(Boolean)) {
      const req = JSON.parse(line)
      requests.push(req)

      const reply =
        req.profile === 'ghost'
          ? { id: req.id, ok: false, error: { code: 'unknown_profile', message: 'no such profile on this host' } }
          : { id: req.id, ok: true, ticket: `tk-${req.purpose}-${req.profile ?? 'own'}`, expires_in: 60 }

      child.stdout.write(`${JSON.stringify(reply)}\n`)
    }
  })
  setTimeout(
    () =>
      child.stdout.write(
        `${JSON.stringify({ type: 'hello', protocol: 1, endpoint: { ...ENDPOINT, instance_id: instance } })}\n`
      ),
    1
  )

  return createChildLineStream(child)
}

function fakeSsh(script: (command: string) => string | Error, instance = 'gw-1') {
  const execs: string[] = []
  const opened: string[] = []
  const requests: any[] = []

  return {
    execs,
    opened,
    requests,
    exec: vi.fn(async (command: string) => {
      execs.push(command)
      const out = script(command)

      if (out instanceof Error) {
        throw out
      }

      return out
    }),
    openLines: vi.fn((command: string) => {
      opened.push(command)

      return ticketsServe(instance, requests)
    })
  }
}

const unregister: Array<() => void> = []

afterEach(() => {
  unregister.splice(0).forEach(fn => fn())
})

describe('the switch', () => {
  test('is on unless the launch argv opts out', () => {
    expect(sshGatewayAttachEnabled([])).toBe(true)
    expect(sshGatewayAttachEnabled(['Hermes', '--local'])).toBe(true)
    expect(sshGatewayAttachEnabled(['Hermes', '--no-ssh-gateway-attach'])).toBe(false)
  })
})

describe('the version rule (probe)', () => {
  test('a current host answers protocol 1 with the purposes Desktop needs', () => {
    expect(parseTicketsProbe(PROBE)).toEqual({
      protocol: 1,
      purposes: expect.arrayContaining(['native-http', 'interactive']),
      windowsServiceSession: false
    })
    expect(
      parseTicketsProbe(
        `noise\n${JSON.stringify({ protocol: 1, purposes: ['native-http', 'native-profile-create', 'native-profile-registry', 'interactive'], windows_service_session: true })}`
      )?.windowsServiceSession
    ).toBe(true)
  })

  test('a host missing any purpose Desktop mints over this path keeps the private serve path', () => {
    // Profile create/rename/delete ask for their own grants: a host that cannot mint them would
    // refuse those requests, so it is not attached at all.
    const all = ['native-http', 'native-profile-create', 'native-profile-registry', 'interactive']

    for (const missing of all) {
      const purposes = all.filter(purpose => purpose !== missing)
      expect(parseTicketsProbe(JSON.stringify({ protocol: 1, purposes })), missing).toBeNull()
    }

    expect(parseTicketsProbe(JSON.stringify({ protocol: 1, purposes: all }))).not.toBeNull()
  })

  test('the required purposes are every purpose a REST grant or a dial can ask for', () => {
    const asked = new Set([
      nativeGrantPurpose('http://127.0.0.1:1/api/config', 'GET'),
      nativeGrantPurpose('http://127.0.0.1:1/api/profiles', 'POST'),
      nativeGrantPurpose('http://127.0.0.1:1/api/profiles/work', 'PATCH'),
      nativeGrantPurpose('http://127.0.0.1:1/api/profiles/work', 'DELETE'),
      'interactive'
    ])

    expect([...REQUIRED_TICKET_PURPOSES].sort()).toEqual([...asked].sort())
  })

  test('anything else keeps the private serve path', () => {
    expect(parseTicketsProbe('')).toBeNull()
    expect(parseTicketsProbe('usage: hermes [-h]')).toBeNull()
    expect(parseTicketsProbe(JSON.stringify({ protocol: 2, purposes: ['native-http', 'interactive'] }))).toBeNull()
    expect(parseTicketsProbe(JSON.stringify({ protocol: 1, purposes: ['native-http'] }))).toBeNull()
    expect(parseTicketsProbe(JSON.stringify({ protocol: 1 }))).toBeNull()
  })

  test('a host whose CLI ran and has no tickets verb probes as null (definite)', async () => {
    const ssh = fakeSsh(() => "hermes gateway: 'tickets' is not a `hermes gateway` command.\n__HERMES_DESKTOP_EXIT=2\n")
    expect(await probeSshGateway(ssh, '"$HOME"\'/.local/bin/hermes\'')).toBeNull()
    expect(ssh.execs).toHaveLength(1)
    expect(ssh.execs[0]).toContain('"$HOME"\'/.local/bin/hermes\' gateway tickets --probe --json 2>/dev/null')
    expect(ssh.execs[0]).toMatch(/echo "__HERMES_DESKTOP_EXIT=\$\?"$/)
  })

  test('a host that ran it and answered without what Desktop needs probes as null (definite)', async () => {
    const answer = JSON.stringify({ protocol: 1, purposes: ['native-http', 'interactive'] })
    expect(
      await probeSshGateway(
        fakeSsh(() => `${answer}\n__HERMES_DESKTOP_EXIT=0\n`),
        'hermes'
      )
    ).toBeNull()
  })

  test('a timed-out probe is indeterminate: it is retried, never read as an old host', async () => {
    let calls = 0

    const slowOnce = fakeSsh(() => {
      calls += 1

      return calls === 1
        ? Object.assign(new Error('SSH timed out'), { kind: 'timeout' })
        : `${PROBE}\n__HERMES_DESKTOP_EXIT=0\n`
    })

    expect((await probeSshGateway(slowOnce, 'hermes'))?.protocol).toBe(1)
    expect(slowOnce.execs).toHaveLength(2)
  })

  test('a probe that stays indeterminate surfaces an error instead of falling back', async () => {
    for (const outcome of [
      () => Object.assign(new Error('SSH timed out'), { kind: 'timeout' }),
      () => Object.assign(new Error('Connection closed'), { kind: 'unreachable' }),
      // The remote watchdog killed a hung CLI: a signal exit, not an answer.
      () => '__HERMES_DESKTOP_EXIT=137\n',
      // The shell never reported an exit status.
      () => ''
    ]) {
      const ssh = fakeSsh(outcome)
      await expect(probeSshGateway(ssh, 'hermes')).rejects.toMatchObject({ kind: 'gateway-probe-indeterminate' })
      expect(ssh.execs).toHaveLength(PROBE_ATTEMPTS)
    }
  })

  test('the probe budget fits a cold first hermes call after an update', () => {
    // That call has been seen to take about 50-60 s.
    expect(PROBE_TIMEOUT_MS).toBeGreaterThanOrEqual(75_000)
  })

  test("the connect deadline, plus the connect before it, ends inside every caller's wait", () => {
    // A host that never answers must surface the attach flow's own error, not a caller's generic
    // timeout: the boot waits (main and renderer share one constant) and a source switch's dial.
    const worstCase = SSH_GATEWAY_CONNECT_DEADLINE_MS + SSH_GATEWAY_CONNECT_HEADROOM_MS

    expect(PROBE_LOCAL_MARGIN_MS).toBeGreaterThan(PROBE_REMOTE_MARGIN_MS)
    expect(worstCase).toBeLessThanOrEqual(DEFAULT_BACKEND_READY_TIMEOUT_MS)
    expect(worstCase).toBeLessThanOrEqual(BACKEND_BOOT_WAIT_TIMEOUT_MS)
    expect(worstCase).toBeLessThanOrEqual(SOURCE_SWITCH_DIAL_TIMEOUT_MS)
    // A first probe that runs to its whole budget still leaves room for a second attempt.
    expect(probeAttemptBoundMs(PROBE_TIMEOUT_MS) + probeAttemptBoundMs(10_000)).toBeLessThanOrEqual(
      SSH_GATEWAY_CONNECT_DEADLINE_MS
    )
  })

  test('each attempt is bounded by the same arithmetic the budget check uses', async () => {
    const ssh = fakeSsh(() => '__HERMES_DESKTOP_EXIT=2\n')

    await probeSshGateway(ssh, 'hermes')
    expect(ssh.exec.mock.calls.map(call => (call as unknown[])[1])).toEqual([
      { timeoutMs: probeAttemptBoundMs(PROBE_TIMEOUT_MS) }
    ])
    expect(probeCommand('hermes')).toContain(`sleep ${(PROBE_TIMEOUT_MS + PROBE_REMOTE_MARGIN_MS) / 1000} `)
  })
})

describe('attach', () => {
  test('commands: profile pinned as a slug, --start only when asked', () => {
    expect(attachCommand('hermes', '', true)).toMatch(
      /^hermes --profile default gateway attach --start --json --timeout \d+ 2>\/dev\/null; echo "__HERMES_DESKTOP_EXIT=\$\?"$/
    )
    expect(attachCommand('hermes', 'Work', false)).toMatch(/^hermes --profile work gateway attach --json /)
    expect(() => attachCommand('hermes', 'bad name;rm', true)).toThrow(/is not a valid profile name/)
    expect(ticketsServeCommand('hermes', 'work')).toBe('hermes --profile work gateway tickets --serve --json')
  })

  test('the default profile is named explicitly, so a saved active_profile on the host is not followed', () => {
    // connection-config resolves `default` (and an unset profile) to ''; `gateway attach` and
    // `tickets --serve` would otherwise run against the CLI's sticky active profile.
    for (const profile of ['', 'default', 'Default']) {
      expect(attachCommand('hermes', profile, true), profile).toMatch(
        /^hermes --profile default gateway attach --start /
      )
      expect(ticketsServeCommand('hermes', profile), profile).toBe(
        'hermes --profile default gateway tickets --serve --json'
      )
    }
  })

  test('a profile that is not a profile name refuses the connect instead of following the saved active_profile', async () => {
    for (const profile of ['../x', 'my profile', '-p']) {
      expect(() => attachCommand('hermes', profile, true), profile).toThrow(
        expect.objectContaining({ kind: 'gateway-attach-refused' })
      )
      expect(() => ticketsServeCommand('hermes', profile), profile).toThrow(/is not a valid profile name/)
    }

    const ssh = fakeSsh(() => PROBE)
    await expect(
      connectSshGateway({
        ssh,
        hermes: 'hermes',
        profile: 'my profile',
        openForward: async () => 1,
        cancelForward: async () => undefined
      })
    ).rejects.toMatchObject({ kind: 'gateway-attach-refused' })
    // Nothing ran on the host: not the probe, not attach.
    expect(ssh.execs).toEqual([])
  })

  test("a ready gateway resolves its endpoint, marked as another host's", async () => {
    const ssh = fakeSsh(() =>
      attachReply({
        state: 'ready',
        endpoint: ENDPOINT,
        ticket: 'x',
        start_context: { windows_service_session: false }
      })
    )
    const { endpoint } = await attachSshGateway(ssh, 'hermes')
    expect(endpoint).toEqual({ ...ENDPOINT, transport: 'ssh' })
  })

  test("a restart wait is attachable; a refusal keeps the gateway's words", async () => {
    const wait = fakeSsh(() => attachReply({ state: 'draining', reason_code: 'restart_wait', endpoint: ENDPOINT }))
    expect((await attachSshGateway(wait, 'hermes')).endpoint.instance_id).toBe('gw-1')

    const refused = fakeSsh(() =>
      attachReply(
        { state: 'incompatible', reason_code: 'runtime_protocol', message: 'gateway incompatible: runtime_protocol' },
        4
      )
    )
    await expect(attachSshGateway(refused, 'hermes')).rejects.toMatchObject({
      kind: 'gateway-attach-refused',
      message: `gateway incompatible: runtime_protocol\n${SSH_GATEWAY_ATTACH_OPT_OUT}`
    })
  })

  test('an attach failure ends with the opt-out; a service session or a bad profile name does not', async () => {
    const optedOut = (error: any) => String(error?.message).endsWith(`\n${SSH_GATEWAY_ATTACH_OPT_OUT}`)
    const failure = (run: () => Promise<unknown>) =>
      run().then(
        () => null,
        error => error
      )

    for (const error of [
      await failure(() =>
        probeSshGateway(
          fakeSsh(() => '__HERMES_DESKTOP_EXIT=137\n'),
          'hermes'
        )
      ),
      await failure(() =>
        attachSshGateway(
          fakeSsh(() =>
            attachReply(
              { state: 'inaccessible', reason_code: 'authorization', message: 'gateway inaccessible: authorization' },
              4
            )
          ),
          'hermes'
        )
      ),
      await failure(() =>
        attachSshGateway(
          fakeSsh(() =>
            attachReply({ state: 'starting', reason_code: 'deadline', message: 'gateway starting: deadline' }, 5)
          ),
          'hermes'
        )
      ),
      await failure(() =>
        attachSshGateway(
          fakeSsh(() => attachReply({ state: 'ready', endpoint: { ...ENDPOINT, api_origin: 'http://10.0.0.1:1' } })),
          'hermes'
        )
      )
    ]) {
      expect(optedOut(error), error?.message).toBe(true)
    }

    const service = fakeSsh(() => attachReply({ state: 'absent', reason_code: 'not_running' }, 5))
    expect(optedOut(await failure(() => attachSshGateway(service, 'hermes', { start: false })))).toBe(false)
    expect(optedOut(await failure(async () => attachCommand('hermes', 'bad name;rm', true)))).toBe(false)
  })

  test('still starting, a dropped command, or no answer are retried as a lost connection', async () => {
    await expect(
      attachSshGateway(
        fakeSsh(() => attachReply({ state: 'starting', reason_code: 'deadline' }, 3)),
        'hermes'
      )
    ).rejects.toMatchObject({ kind: 'gateway-attach-retry' })
    await expect(
      attachSshGateway(
        fakeSsh(() => new Error('Connection closed')),
        'hermes'
      )
    ).rejects.toMatchObject({ kind: 'gateway-attach-retry' })
    await expect(
      attachSshGateway(
        fakeSsh(() => '__HERMES_DESKTOP_EXIT=1\n'),
        'hermes'
      )
    ).rejects.toMatchObject({ kind: 'gateway-attach-retry' })
  })

  test('the Windows service-session rule: attach only; nothing running names the remedy', async () => {
    const ssh = fakeSsh(() => attachReply({ state: 'absent', reason_code: 'no_gateway' }, 7))
    await expect(attachSshGateway(ssh, 'hermes', { start: false })).rejects.toMatchObject({
      kind: 'gateway-not-running',
      message: SERVICE_SESSION_NOT_RUNNING
    })
    expect(ssh.execs[0]).not.toContain('--start')
  })

  test('an endpoint that is not a loopback session authority is refused', async () => {
    for (const bad of [
      { ...ENDPOINT, api_origin: 'http://10.0.0.5:47001' },
      { ...ENDPOINT, capabilities: [] },
      { ...ENDPOINT, api_origin: 'http://127.0.0.1:47001/x' }
    ]) {
      await expect(
        attachSshGateway(
          fakeSsh(() => attachReply({ state: 'ready', endpoint: bad })),
          'hermes'
        )
      ).rejects.toMatchObject({ kind: 'gateway-attach-protocol' })
    }
  })
})

describe('connectSshGateway', () => {
  const deps = (ssh: any, extra: object = {}) => {
    const forwards: any[] = []
    const cancels: any[] = []

    return {
      forwards,
      cancels,
      deps: {
        ssh,
        hermes: 'hermes',
        profile: '',
        openForward: vi.fn(async (remotePort: number, remoteHost: string) => {
          forwards.push([remotePort, remoteHost])

          return 51000
        }),
        cancelForward: vi.fn(async (localPort: number, remotePort: number, remoteHost: string) => {
          cancels.push([localPort, remotePort, remoteHost])
        }),
        ...extra
      }
    }
  }

  test('a missed hello cools both the warm channel and a fresh attach, not a sibling profile', async () => {
    vi.useFakeTimers()
    try {
      const ssh = Object.assign(
        fakeSsh(() => PROBE),
        { host: 'slow-hello' }
      )
      const stdout = new PassThrough()
      ssh.openLines.mockImplementationOnce(() =>
        createChildLineStream(Object.assign(new EventEmitter(), { stdout, kill: vi.fn() }))
      )
      const tickets = createSshGatewayTickets(ssh, 'hermes', { ...ENDPOINT, transport: 'ssh' } as GatewayEndpoint)
      const failed = expect(tickets.mint('interactive')).rejects.toMatchObject({ kind: 'line-channel-timeout' })
      await vi.advanceTimersByTimeAsync(20_000)
      await failed
      // The abandoned child can still flush a valid hello during shutdown.
      stdout.write(`${JSON.stringify({ type: 'hello', protocol: 1, endpoint: ENDPOINT })}\n`)
      const retry = { ...ssh }
      await expect(connectSshGateway(deps(retry, { profile: 'Default' }).deps)).rejects.toMatchObject({
        kind: 'gateway-attach-retry',
        message: expect.stringMatching(/^Retry paused for [45] s\.\nGateway ticket channel: .*no hello/)
      })
      expect(ssh.execs).toHaveLength(0)
      await expect(tickets.mint('native-http')).rejects.toThrow(/no hello/)
      expect(ssh.openLines).toHaveBeenCalledTimes(1)
      const sibling = createSshGatewayTickets(ssh, 'hermes', ENDPOINT as GatewayEndpoint, { profile: 'other' })
      const grant = sibling.mint('interactive')
      await vi.advanceTimersByTimeAsync(5)
      expect(await grant).toBe('tk-interactive-own')
      await vi.advanceTimersByTimeAsync(10_000)
      // A new hello resets the delay, even if a later request on that stream stalls.
      ssh.openLines.mockImplementationOnce(() => ({ ...ticketsServe(), write: vi.fn() }))
      const stalled = expect(tickets.mint('native-http')).rejects.toMatchObject({ kind: 'line-channel-timeout' })
      await vi.advanceTimersByTimeAsync(15_010)
      await stalled
      await expect(tickets.mint('interactive')).rejects.toMatchObject({ kind: 'line-channel-timeout' })
      await vi.advanceTimersByTimeAsync(5_000)
      const recovered = tickets.mint('native-http')
      await vi.advanceTimersByTimeAsync(5)
      expect(await recovered).toBe('tk-native-http-own')
    } finally {
      vi.useRealTimers()
    }
  })

  test('a retryable attach failure backs off across replacement SSH transports', async () => {
    vi.useFakeTimers()
    try {
      let time = 0
      const now = () => time
      const ssh = Object.assign(
        fakeSsh(command =>
          command.includes('--probe') ? PROBE : attachReply({ state: 'starting', reason_code: 'deadline' }, 5)
        ),
        { host: 'slow-attach' }
      )
      const connect = () =>
        expect(connectSshGateway(deps({ ...ssh }, { now }).deps)).rejects.toMatchObject({
          kind: 'gateway-attach-retry'
        })
      await Promise.all([connect(), connect()])
      await expect(connectSshGateway(deps({ ...ssh }, { now }).deps)).rejects.toMatchObject({
        kind: 'gateway-attach-retry',
        message: expect.stringMatching(/^Retry paused for [45] s\.\n.*deadline/)
      })
      time = 3_999
      await expect(connectSshGateway(deps({ ...ssh }, { now }).deps)).rejects.toThrow(/^Retry paused for 1 s\./)
      time = 0
      expect(ssh.execs).toHaveLength(4)
      // Concurrent failures count once. Each window expires by its cap, not before 80% of it.
      for (const delay of [5000, 10000, 20000, 40000, 60000, 60000]) {
        const before = ssh.execs.length
        time += delay * 0.75
        await connect()
        expect(ssh.execs).toHaveLength(before)
        time += delay * 0.25
        await connect()
        expect(ssh.execs).toHaveLength(before + 2)
      }

      const slow = Object.assign(
        fakeSsh(() => {
          time += 70_000
          return PROBE
        }),
        { host: 'slow-probe' }
      )
      for (const keyPath of ['a', 'a', 'b']) {
        await expect(connectSshGateway(deps({ ...slow, keyPath }, { now }).deps)).rejects.toMatchObject({
          kind: 'gateway-attach-retry'
        })
      }
      expect(slow.execs).toHaveLength(2)

      for (const kind of ['superseded', 'auth-failed', 'interactive-auth', 'host-key-changed']) {
        const denied = Object.assign(
          fakeSsh(command => (command.includes('--probe') ? PROBE : Object.assign(new Error(kind), { kind }))),
          { host: 'denied' }
        )
        await expect(connectSshGateway(deps(denied).deps)).rejects.toThrow(kind)
        await expect(connectSshGateway(deps(denied).deps)).rejects.toThrow(kind)
        expect(denied.execs).toHaveLength(4)
      }
    } finally {
      vi.useRealTimers()
    }
  })

  test('a reconnect leaves a gateway stopped on purpose alone until the user starts it; a crashed one is started', async () => {
    let absent: null | string = null

    const ssh = Object.assign(
      fakeSsh(command => {
        if (command.includes('--probe')) {
          return PROBE
        }

        if (absent && !command.includes('--start')) {
          return attachReply({ state: 'absent', reason_code: absent }, 5)
        }

        absent = null

        return attachReply({ state: 'ready', endpoint: ENDPOINT })
      }),
      { host: 'stopped-host' }
    )

    const connect = () => connectSshGateway(deps(ssh, { connectionId: 'box' }).deps)
    const started = () => ssh.execs.filter(command => command.includes('--start')).length

    await connect()
    expect(started()).toBe(1)

    absent = 'not_running'
    await connect()
    expect(started()).toBe(2)

    absent = 'stopped'
    await expect(connect()).rejects.toMatchObject({ kind: 'gateway-stopped' })
    // The paused redial keeps saying so.
    await expect(connect()).rejects.toMatchObject({ kind: 'gateway-stopped' })
    expect(started()).toBe(2)

    allowSshGatewayStart('box')
    await connect()
    expect(started()).toBe(3)
  })

  test('Start on one saved connection leaves another gateway stopped on the same SSH login alone', async () => {
    const running = new Set(['alpha', 'beta'])

    const ssh = Object.assign(
      fakeSsh(command => {
        if (command.includes('--probe')) {
          return PROBE
        }

        const profile = ['alpha', 'beta', 'gamma'].find(name => command.includes(name)) ?? ''

        if (command.includes('--start')) {
          running.add(profile)
        }

        return running.has(profile)
          ? attachReply({ state: 'ready', endpoint: ENDPOINT })
          : attachReply({ state: 'absent', reason_code: 'stopped' }, 5)
      }),
      { host: 'two-gateways' }
    )

    let time = 0
    const connect = (profile: string) =>
      connectSshGateway(deps(ssh, { connectionId: `row-${profile}`, now: () => time, profile }).deps)

    await connect('alpha')
    await connect('beta')
    running.clear()
    await expect(connect('alpha')).rejects.toMatchObject({ kind: 'gateway-stopped' })
    await expect(connect('beta')).rejects.toMatchObject({ kind: 'gateway-stopped' })

    // beta's background redial comes first.
    time = 60_000
    allowSshGatewayStart('row-alpha')
    await expect(connect('beta')).rejects.toMatchObject({ kind: 'gateway-stopped' })
    await connect('alpha')
    expect([...running]).toEqual(['alpha'])

    // Asked once: stopped again, it stays stopped.
    running.clear()
    await expect(connect('alpha')).rejects.toMatchObject({ kind: 'gateway-stopped' })

    // A connection added to the same login later still starts Hermes on its first connect.
    await connect('gamma')
    expect(running.size).toBe(1)
  })

  test('an old host returns null without attaching or forwarding', async () => {
    const ssh = fakeSsh(command => (command.includes('--probe') ? '__HERMES_DESKTOP_EXIT=2\n' : 'unexpected'))
    const { deps: d, forwards } = deps(ssh)
    expect(await connectSshGateway(d)).toBeNull()
    expect(ssh.execs).toHaveLength(1)
    expect(forwards).toHaveLength(0)
    expect(ssh.opened).toHaveLength(0)
  })

  test('an indeterminate probe fails the connect: no attach, no forward, no fallback', async () => {
    const ssh = fakeSsh(command =>
      command.includes('--probe') ? Object.assign(new Error('SSH timed out'), { kind: 'timeout' }) : 'unexpected'
    )
    const { deps: d, forwards } = deps(ssh)
    await expect(connectSshGateway(d)).rejects.toMatchObject({ kind: 'gateway-probe-indeterminate' })
    expect(ssh.execs.every(command => command.includes('--probe'))).toBe(true)
    expect(forwards).toHaveLength(0)
  })

  test('probe, attach --start, forward api_origin, open tickets --serve, mint; detach never stops the gateway', async () => {
    const ssh = fakeSsh(command =>
      command.includes('--probe') ? PROBE : attachReply({ state: 'ready', endpoint: ENDPOINT })
    )
    const { deps: d, forwards, cancels } = deps(ssh, { profile: 'work' })
    const gateway = (await connectSshGateway(d))!

    expect(ssh.execs[1]).toMatch(/^hermes --profile work gateway attach --start --json/)
    expect(forwards).toEqual([[47001, '127.0.0.1']])
    expect(ssh.opened).toEqual(['hermes --profile work gateway tickets --serve --json'])
    expect(gateway.baseUrl).toBe('http://127.0.0.1:51000')
    expect(gateway.endpoint.transport).toBe('ssh')
    expect(gateway.started).toBe(true)

    expect(await gateway.tickets.mint('interactive', 'other')).toBe('tk-interactive-own')
    expect(await gateway.tickets.mint('native-http', 'other')).toBe('tk-native-http-other')
    expect(ssh.requests.map(r => [r.purpose, r.profile])).toEqual([
      ['interactive', undefined],
      ['native-http', 'other']
    ])
    await expect(gateway.tickets.mint('native-http', 'ghost')).rejects.toMatchObject({
      kind: 'gateway-profile-refused',
      message: 'no such profile on this host'
    })

    const execsBefore = ssh.execs.length
    await gateway.detach()
    expect(cancels).toEqual([[51000, 47001, '127.0.0.1']])
    // Detach runs no remote command at all: nothing that could stop the gateway or a turn.
    expect(ssh.execs).toHaveLength(execsBefore)
    await expect(gateway.tickets.mint('native-http')).rejects.toThrow(/^Gateway ticket channel/)
  })

  test('a Windows service-session host is attached without --start', async () => {
    const probe = JSON.stringify({
      protocol: 1,
      purposes: ['native-http', 'native-profile-create', 'native-profile-registry', 'interactive'],
      windows_service_session: true
    })
    const ssh = fakeSsh(command =>
      command.includes('--probe') ? probe : attachReply({ state: 'ready', endpoint: ENDPOINT })
    )
    const gateway = (await connectSshGateway(deps(ssh).deps))!
    expect(ssh.execs[1]).not.toContain('--start')
    expect(gateway.started).toBe(false)
    await gateway.detach()
  })

  test('a ticket command that reaches another gateway than attach did fails and detaches', async () => {
    const ssh = fakeSsh(
      command => (command.includes('--probe') ? PROBE : attachReply({ state: 'ready', endpoint: ENDPOINT })),
      'gw-2'
    )
    const { deps: d, cancels } = deps(ssh)
    await expect(connectSshGateway(d)).rejects.toMatchObject({ kind: 'gateway-changed' })
    expect(cancels).toEqual([[51000, 47001, '127.0.0.1']])
  })

  // A host whose commands take `took` ms (null: hangs until the local bound) on a fake clock.
  const timedSsh = (clock: { t: number }, took: (command: string) => null | number) => {
    const ssh = fakeSsh(() => '')

    ssh.exec = vi.fn(async (command: string, options?: { timeoutMs?: number }) => {
      ssh.execs.push(command)
      const bound = options?.timeoutMs ?? Infinity
      const ms = took(command)

      if (ms === null || ms >= bound) {
        clock.t += bound

        throw Object.assign(new Error('SSH timed out'), { kind: 'timeout' })
      }

      clock.t += ms

      return command.includes('--probe')
        ? `${PROBE}\n__HERMES_DESKTOP_EXIT=0\n`
        : attachReply({ state: 'ready', endpoint: ENDPOINT })
    })

    return ssh
  }

  test("a host whose probe never answers fails with the probe's error by the connect deadline", async () => {
    const clock = { t: 0 }
    const ssh = timedSsh(clock, () => null)
    const { deps: d, forwards } = deps(ssh, { now: () => clock.t })

    await expect(connectSshGateway(d)).rejects.toMatchObject({ kind: 'gateway-probe-indeterminate' })
    expect(ssh.execs).toHaveLength(PROBE_ATTEMPTS)
    expect(clock.t).toBeLessThanOrEqual(SSH_GATEWAY_CONNECT_DEADLINE_MS)
    expect(forwards).toHaveLength(0)
  })

  test('a retried probe gets only what is left of the one deadline', async () => {
    // The first probe runs out its whole budget; the second would answer after 60 s.
    const clock = { t: 0 }
    let probes = 0
    const ssh = timedSsh(clock, command => (command.includes('--probe') ? (++probes === 1 ? null : 60_000) : null))
    const { deps: d } = deps(ssh, { now: () => clock.t })

    await expect(connectSshGateway(d)).rejects.toMatchObject({ kind: 'gateway-probe-indeterminate' })
    expect((ssh.exec.mock.calls[1] as unknown[])[1]).toEqual({
      timeoutMs: SSH_GATEWAY_CONNECT_DEADLINE_MS - probeAttemptBoundMs(PROBE_TIMEOUT_MS)
    })
    expect(clock.t).toBeLessThanOrEqual(SSH_GATEWAY_CONNECT_DEADLINE_MS)
  })

  test('a late probe answer that leaves no room to attach fails as a retry, not past the deadline', async () => {
    const clock = { t: 0 }
    let probes = 0
    const ssh = timedSsh(clock, command => (command.includes('--probe') ? (++probes === 1 ? null : 20_000) : 1_000))
    const { deps: d } = deps(ssh, { now: () => clock.t })

    await expect(connectSshGateway(d)).rejects.toMatchObject({ kind: 'gateway-attach-retry' })
    // No attach was started that could outlast the deadline.
    expect(ssh.execs.filter(command => command.includes('gateway attach'))).toHaveLength(0)
    expect(clock.t).toBeLessThanOrEqual(SSH_GATEWAY_CONNECT_DEADLINE_MS)
  })

  test('attach gets the rest of the deadline, and its remote wait shrinks with it', async () => {
    const clock = { t: 0 }
    const ssh = timedSsh(clock, command => (command.includes('--probe') ? 5_000 : null))
    const { deps: d } = deps(ssh, { now: () => clock.t })

    await expect(connectSshGateway(d)).rejects.toMatchObject({ kind: 'gateway-attach-retry' })
    const attachBound = SSH_GATEWAY_CONNECT_DEADLINE_MS - 5_000 - ATTACH_FOLLOW_UP_RESERVE_MS
    expect(attachBound).toBeLessThan(ATTACH_TIMEOUT_MS)
    expect((ssh.exec.mock.calls[1] as unknown[])[1]).toEqual({ timeoutMs: attachBound })
    expect(ssh.execs[1]).toContain(`--timeout ${Math.floor((attachBound - 15_000) / 1000)} `)
    expect(clock.t + ATTACH_FOLLOW_UP_RESERVE_MS).toBeLessThanOrEqual(SSH_GATEWAY_CONNECT_DEADLINE_MS)
  })

  test('a cold first probe (about 60 s) still attaches inside the deadline', async () => {
    const clock = { t: 0 }
    const ssh = timedSsh(clock, command => (command.includes('--probe') ? 60_000 : 5_000))
    const gateway = (await connectSshGateway(deps(ssh, { now: () => clock.t }).deps))!

    expect(gateway.endpoint.instance_id).toBe('gw-1')
    expect(clock.t).toBeLessThanOrEqual(SSH_GATEWAY_CONNECT_DEADLINE_MS - ATTACH_FOLLOW_UP_RESERVE_MS)
    await gateway.detach()
  })

  test('an IPv6 loopback gateway is forwarded to, and released from, the address it advertised', async () => {
    const v6 = { ...ENDPOINT, api_origin: 'http://[::1]:47001' }
    const ssh = fakeSsh(command =>
      command.includes('--probe') ? PROBE : attachReply({ state: 'ready', endpoint: v6 })
    )
    const { deps: d, forwards, cancels } = deps(ssh)
    const gateway = (await connectSshGateway(d))!

    // ssh -L takes a bracketed IPv6 host; 127.0.0.1 would reach nothing on a `::1` listener.
    expect(forwards).toEqual([[47001, '[::1]']])
    expect(gateway.remoteHost).toBe('[::1]')
    await gateway.detach()
    expect(cancels).toEqual([[51000, 47001, '[::1]']])
  })
})

describe('the remote branch of the native helpers', () => {
  const remote: GatewayEndpoint = { ...ENDPOINT, transport: 'ssh' }
  const baseUrl = 'http://127.0.0.1:51000'

  function register() {
    const mint = vi.fn(async (purpose: string, profile?: null | string) => `${purpose}:${profile ?? 'own'}`)
    unregister.push(registerRemoteGatewayTickets(baseUrl, remote, { mint }))

    return mint
  }

  test('REST grants come from the host by profile name, against the tunnel origin', async () => {
    const mint = register()
    const descriptor = sshGatewayConnectionDescriptor({
      baseUrl,
      endpoint: remote,
      source: 'registry:x',
      hostLabel: 'me@box',
      ownershipId: 'o1'
    })

    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/config`)).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-http:own'
    })
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/sessions?profile=work`)).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-http:work'
    })
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/sessions?profile=default`)).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-http:default'
    })
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/profiles`, undefined, 'POST')).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-profile-create:own'
    })
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/profiles/work`, undefined, 'DELETE')).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-profile-registry:work'
    })
    await expect(nativeGatewayHttpHeaders(descriptor, 'http://127.0.0.1:47001/api/config')).rejects.toThrow(
      'origin mismatch'
    )
    expect(mint).toHaveBeenCalledTimes(5)
  })

  test('agent setup and updates use the reviewed remote copy, not the launch profile or the catalog path', async () => {
    const mint = register()
    const descriptor = sshGatewayConnectionDescriptor({
      baseUrl,
      endpoint: remote,
      source: 'registry:x',
      hostLabel: 'me@box',
      ownershipId: 'o1'
    })
    const catalog = `${baseUrl}/api/profiles/catalog`

    await nativeGatewayHttpHeaders(descriptor, `${catalog}/setup?id=studio&name=current`)
    await nativeGatewayHttpHeaders(descriptor, `${catalog}/setup`, undefined, 'POST', { name: 'work' })
    await nativeGatewayHttpHeaders(descriptor, `${catalog}/update`, undefined, 'POST', { name: 'current' })
    expect(mint.mock.calls).toEqual([
      ['native-http', 'current'],
      ['native-http', 'work'],
      ['native-http', 'current']
    ])
  })

  test('a linked profile (profiles/work -> /data/work) still asks the host for the default profile by name', async () => {
    const linked: GatewayEndpoint = { ...remote, profile_id: '/data/work' }
    const mint = vi.fn(async (purpose: string, profile?: null | string) => `${purpose}:${profile ?? 'own'}`)
    unregister.push(registerRemoteGatewayTickets(baseUrl, linked, { mint }))
    const descriptor = sshGatewayConnectionDescriptor({
      baseUrl,
      endpoint: linked,
      source: 'registry:x',
      hostLabel: 'me@box',
      ownershipId: 'o1'
    })

    // The attached home's path names no profile; the host resolves "default" itself, and its own
    // name ("work") back to its own home.
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/sessions?profile=default`)).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-http:default'
    })
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/sessions?profile=work`)).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-http:work'
    })
    expect(await nativeGatewayHttpHeaders(descriptor, `${baseUrl}/api/config`)).toEqual({
      'X-Hermes-Gateway-Ticket': 'native-http:own'
    })
  })

  test('a socket dial mints a host-scoped interactive ticket', async () => {
    const mint = register()

    const url = await localGatewayDial({
      ensure: async () => ({ baseUrl, gatewayEndpoint: remote }),
      forget: () => undefined,
      launchHome: '/local/home',
      prepare: (origin, ticket) => `${origin}#${ticket}`,
      profile: 'work'
    })

    expect(url).toBe(`${baseUrl}#interactive:own`)
    expect(mint).toHaveBeenCalledWith('interactive', null)
  })

  test('the dial redial hands the failed descriptor to forget', async () => {
    const forget = vi.fn()
    const failed = { baseUrl, gatewayEndpoint: remote }
    let ensures = 0

    await localGatewayDial({
      ensure: async () => {
        ensures += 1

        if (ensures === 2) {
          unregister.push(registerRemoteGatewayTickets(baseUrl, remote, { mint: async () => 't' }))
        }

        return failed
      },
      forget,
      launchHome: '/local/home',
      prepare: (_origin, ticket) => ticket,
      profile: ''
    })

    expect(forget).toHaveBeenCalledWith(failed)
  })

  test('a detached connection reads as a gone owner: the redial forgets and re-ensures once', async () => {
    const forget = vi.fn()
    const mint = vi.fn(async () => 'fresh')
    let ensures = 0

    const url = await localGatewayDial({
      ensure: async () => {
        ensures += 1

        if (ensures === 2) {
          unregister.push(registerRemoteGatewayTickets(baseUrl, remote, { mint }))
        }

        return { baseUrl, gatewayEndpoint: remote }
      },
      forget,
      launchHome: '/local/home',
      prepare: (_origin, ticket) => ticket,
      profile: ''
    })

    expect(url).toBe('fresh')
    expect(forget).toHaveBeenCalledTimes(1)
  })

  test('every explicit profile name is passed to the host, which resolves its own', () => {
    expect(remoteTicketProfile('')).toBeNull()
    expect(remoteTicketProfile('current')).toBeNull()
    expect(remoteTicketProfile('default')).toBe('default')
    expect(remoteTicketProfile('work')).toBe('work')
    expect(() => remoteTicketProfile('../x')).toThrow('Invalid profile route')
  })

  test('the descriptor is data only, so it crosses IPC', () => {
    const descriptor = sshGatewayConnectionDescriptor({
      baseUrl,
      endpoint: remote,
      source: 'registry:x',
      hostLabel: 'me@box',
      ownershipId: 'o1'
    })
    expect(structuredClone(descriptor)).toEqual(descriptor)
    expect(descriptor).toMatchObject({
      authMode: 'native',
      mode: 'remote',
      remoteKind: 'ssh',
      token: '',
      wsUrl: 'ws://127.0.0.1:51000/api/ws?native_dial=unminted'
    })
  })

  test('createSshGatewayTickets maps a channel failure to a stale-owner error', async () => {
    const ssh = fakeSsh(() => '', 'gw-1')
    const tickets = createSshGatewayTickets(ssh, 'hermes', remote)
    expect(await tickets.mint('native-http')).toBe('tk-native-http-own')
    await tickets.close()
    await expect(tickets.mint('native-http')).rejects.toThrow(/^Gateway ticket channel/)
  })

  test.each([
    [0, 'a request caught by the idle end is asked again'],
    [255, 'a dropped link is not']
  ])('a ticket command that ends with %i under a request: %s', async code => {
    const ssh = fakeSsh(() => '', 'gw-1')
    const child: any = Object.assign(new EventEmitter(), { stdout: new PassThrough(), kill: vi.fn() })
    child.stdin = Object.assign(new EventEmitter(), { end: vi.fn(), write: () => child.emit('close', code) })
    ssh.openLines.mockImplementationOnce(() => createChildLineStream(child))
    const minted = createSshGatewayTickets(ssh, 'hermes', remote)
      .mint('native-http')
      .catch(error => error)
    child.stdout.write(`${JSON.stringify({ type: 'hello', protocol: 1, endpoint: ENDPOINT })}\n`)
    expect(await minted).toEqual(
      code === 0 ? 'tk-native-http-own' : expect.objectContaining({ kind: 'line-channel-closed' })
    )
  })
})

describe('detach-only lifecycle', () => {
  test('disconnect/quit of an attached connection closes its ticket command, forward and transport, and runs no remote command', async () => {
    const ssh: any = fakeSsh(command =>
      command.includes('--probe') ? PROBE : attachReply({ state: 'ready', endpoint: ENDPOINT })
    )
    ssh.cancelForward = vi.fn(async () => undefined)
    ssh.close = vi.fn(async () => undefined)

    const gateway = (await connectSshGateway({
      ssh,
      hermes: 'hermes',
      openForward: async () => 51000,
      cancelForward: (l, r) => ssh.cancelForward(l, r)
    }))!

    const unregisterGatewayTickets = registerRemoteGatewayTickets(gateway.baseUrl, gateway.endpoint, gateway.tickets)
    const state = {
      ssh,
      gateway,
      unregisterGatewayTickets,
      localPort: 51000,
      remotePort: 47001,
      remoteHost: gateway.remoteHost,
      ownershipId: 'o1'
    }
    const execsBefore = ssh.execs.length

    // main.ts teardownSshConnection: the gateway branch's cleanupRemote.
    await teardownSshState(state, { cleanupRemote: () => releaseSshGatewayState(state) })

    expect(ssh.execs).toHaveLength(execsBefore)
    expect(ssh.cancelForward).toHaveBeenCalledWith(51000, 47001, '127.0.0.1')
    expect(ssh.close).toHaveBeenCalledTimes(1)
    // The descriptor's minter is gone: a request on it reads as a gone owner (redial attaches again).
    await expect(
      nativeGatewayHttpHeaders(
        { baseUrl: gateway.baseUrl, gatewayEndpoint: gateway.endpoint },
        `${gateway.baseUrl}/api/config`
      )
    ).rejects.toThrow('Gateway ticket channel is closed')
  })

  test('release is safe on a state without a gateway and when unregister throws', async () => {
    await releaseSshGatewayState({})
    const close = vi.fn(async () => undefined)

    await expect(
      releaseSshGatewayState({
        gateway: { tickets: { close } } as any,
        unregisterGatewayTickets: () => {
          throw new Error('boom')
        }
      })
    ).rejects.toThrow('boom')
    expect(close).toHaveBeenCalled()
  })
})

describe('discarding a dead transport', () => {
  test('releases the attachment before the state is dropped, and nothing reopens a ticket command through it', async () => {
    let opens = 0
    const order: string[] = []

    const ssh: any = {
      exec: async () => '',
      close: async () => {
        order.push('close')
      },
      openLines: () => {
        opens += 1
        throw new Error('the retired transport was reopened')
      }
    }

    const endpoint: GatewayEndpoint = { ...ENDPOINT, transport: 'ssh' }
    const baseUrl = 'http://127.0.0.1:51000'
    const tickets = createSshGatewayTickets(ssh, 'hermes', endpoint)
    const registered = registerRemoteGatewayTickets(baseUrl, endpoint, tickets)
    const states = new Map<string, any>()

    states.set('office', {
      ssh,
      gateway: { tickets },
      unregisterGatewayTickets: () => {
        order.push(`unregister (state cached: ${states.has('office')})`)
        registered()
      }
    })

    await discardDeadSshState(states, 'office', scope => order.push(`keepalive ${scope}`))

    expect(order).toEqual(['unregister (state cached: true)', 'close', 'keepalive office'])
    expect(states.has('office')).toBe(false)
    // A request still holding the old descriptor reads as a gone owner and opens nothing.
    await expect(
      nativeGatewayHttpHeaders({ baseUrl, gatewayEndpoint: endpoint }, `${baseUrl}/api/status`)
    ).rejects.toThrow('Gateway ticket channel is closed')
    await expect(tickets.mint('native-http')).rejects.toThrow(/^Gateway ticket channel/)
    expect(opens).toBe(0)
  })

  test('a private-serve state goes exactly as before: close, keepalive, drop', async () => {
    const order: string[] = []
    const states = new Map<string, any>([
      [
        'box',
        {
          ssh: {
            close: async () => {
              order.push('close')
            }
          }
        }
      ]
    ])
    await discardDeadSshState(states, 'box', scope => order.push(`keepalive ${scope}`))
    expect(order).toEqual(['close', 'keepalive box'])
    expect(states.size).toBe(0)
  })

  test('does not stop keepalive or delete a replacement entry installed while close() is in flight', async () => {
    let finishClose: () => void = () => undefined
    const stale = {
      ssh: {
        close: () =>
          new Promise<void>(resolve => {
            finishClose = resolve
          })
      }
    }
    const replacementClose = vi.fn(async () => undefined)
    const replacement = { ssh: { close: replacementClose } }
    const stopKeepalive = vi.fn()
    const states = new Map<string, any>([['box', stale]])

    const pending = discardDeadSshState(states, 'box', stopKeepalive, stale)
    states.set('box', replacement)
    finishClose()
    await pending

    expect(states.get('box')).toBe(replacement)
    expect(stopKeepalive).not.toHaveBeenCalled()

    // Calling discard again with the stale reference is a complete no-op.
    await discardDeadSshState(states, 'box', stopKeepalive, stale)
    expect(replacementClose).not.toHaveBeenCalled()
    expect(states.get('box')).toBe(replacement)
  })
})

describe('the connection IPC handlers', () => {
  // ipcRenderer.invoke rejects with a fresh Error built from the message alone.
  const throughInvoke = (error: unknown) =>
    new Error(`Error invoking remote method 'hermes:connection': ${String(error)}`)

  test('an attach failure reaches the renderer with its kind and its whole message', async () => {
    const message = `gateway inaccessible: authorization\n${SSH_GATEWAY_ATTACH_OPT_OUT}`
    const handler = withSshGatewayAttachKind(async () => {
      throw Object.assign(new Error(message), { kind: 'gateway-attach-refused' })
    })
    const rejection = await handler().catch(throughInvoke)

    expect(rejection.message).toBe(
      `Error invoking remote method 'hermes:connection': Error: [ssh-gateway-attach:gateway-attach-refused] ${message}`
    )
  })

  test('other failures and results pass through unchanged', async () => {
    const transport = Object.assign(new Error('ssh timed out after 15000ms'), { kind: 'timeout' })

    await expect(withSshGatewayAttachKind(async () => Promise.reject(transport))()).rejects.toBe(transport)
    await expect(withSshGatewayAttachKind(async (value: number) => value + 1)(1)).resolves.toBe(2)
  })
})
