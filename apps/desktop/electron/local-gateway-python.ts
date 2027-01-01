import { type ChildProcessWithoutNullStreams, spawn } from 'node:child_process'
import { statSync } from 'node:fs'
import path from 'node:path'

import { type GatewayTicketPurpose, TICKET_RUNTIME_UNAVAILABLE } from './local-gateway'
import { hiddenWindowsChildOptions, windowsShellCommand } from './windows-child-options'

interface TicketEndpoint {
  profile_id: string
  instance_id: string
  runtime_protocol: number
  /** Multiplexer home whose control socket mints tickets for a served secondary. */
  control_home?: string | null
}

// Reuse the runtime's bounded control client: POSIX home/ACL/socket checks and
// Windows pipe server PID/SID validation have one canonical implementation.
// Profile-blind: `home` comes from each request's endpoint, never HERMES_HOME, so one
// helper process can serve every local profile.
// Several mints run at once, so a gateway slow to answer for one profile holds up no other. One that
// is busy is asked again inside the caller's own 10 s: giving up on it runs its whole start again (#170866).
const TICKET_SCRIPT = `
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
replies, sys.stdout = sys.stdout, sys.stderr
from hermes_cli.gateway_client import _session_ticket
from hermes_cli.gateway_runtime_discovery import DiscoveryError, _private_node
lock = threading.Lock()
def mint(request):
    endpoint = SimpleNamespace(**{'control_home': None, **request['endpoint']})
    home = Path(endpoint.profile_id)
    if str(home.resolve()) != endpoint.profile_id or endpoint.runtime_protocol != 1:
        raise ValueError('invalid ticket endpoint')
    if os.name != 'nt':
        _private_node(home, kind='directory', home=True)
    ask = lambda: _session_ticket(home, endpoint, purpose=request['purpose'],
                                  scope='host' if request['purpose'] == 'interactive' else None)
    try:
        return ask()
    except TimeoutError:
        return ask()
def answer(request):
    try:
        reply = {'id': request['id'], 'ticket': mint(request)}
    except DiscoveryError as exc:
        reply = {'id': request['id'], 'error': exc.reason}
    except Exception:
        reply = {'id': request['id'], 'error': 'ticket_failed'}
    with lock:
        print(json.dumps(reply), file=replies, flush=True)
workers = ThreadPoolExecutor(4)
while True:
    line = sys.stdin.buffer.readline(65537)
    if len(line) > 65536 or not line.endswith(b'\\n'):
        break
    workers.submit(answer, json.loads(line))
os._exit(0)
`

interface PendingTicket {
  resolve: (ticket: string) => void
  reject: (error: Error) => void
  timer: ReturnType<typeof setTimeout>
}

const bridges = new Map<string, TicketBridge>()
let bridgeGeneration = 0
let bridgesHeld = false

/**
 * Reuse one private helper per runtime + shared env, whichever profile asks: the profile travels
 * in each request, so three local profiles cost one Windows CreateProcessW per app run, not one
 * per profile per five-minute refresh (#163475).
 */
class TicketBridge {
  private child: ChildProcessWithoutNullStreams
  private pending = new Map<number, PendingTicket>()
  /** Ids whose caller already gave up; a late answer for one is dropped, not treated as drift. */
  private withdrawn = new Set<number>()
  private sequence = 0
  private output = ''
  private closed = false

  constructor(
    command: string,
    cwd: string,
    env: NodeJS.ProcessEnv,
    private key: string
  ) {
    // SAFETY: stdio is explicitly ['pipe', 'pipe', 'pipe'], so stdin/stdout/stderr are non-null streams.
    this.child = spawn(
      command,
      ['-P', '-u', '-c', TICKET_SCRIPT],
      hiddenWindowsChildOptions({
        cwd,
        env,
        shell: false,
        stdio: ['pipe', 'pipe', 'pipe']
      })
    ) as ChildProcessWithoutNullStreams
    this.child.stderr.resume()
    this.child.stdout.setEncoding('utf8')
    this.child.stdout.on('data', data => this.receive(String(data)))
    this.child.on('error', () => this.dispose())
    this.child.stdin.on('error', () => this.dispose())
    this.child.on('close', () => this.dispose())
  }

  request(endpoint: TicketEndpoint, purpose: GatewayTicketPurpose): Promise<string> {
    if (this.closed) {
      return Promise.reject(new Error('Gateway ticket bootstrap failed'))
    }

    const id = ++this.sequence
    const request = JSON.stringify({ id, endpoint, purpose }) + '\n'

    if (Buffer.byteLength(request) > 65536) {
      return Promise.reject(new Error('Gateway ticket request too large'))
    }

    // One caller's deadline, never a bridge teardown: the helper is shared by every profile, so
    // a slow mint must not SIGKILL the concurrent mints beside it and force a fresh Windows
    // CreateProcessW. TICKET_SCRIPT asks at most twice and _session_ticket bounds each ask at
    // 5 s, so a wedged owner cannot hold one of its workers forever; exit, EOF,
    // spawn failure or protocol drift stay fatal below.
    const { promise, resolve, reject } = Promise.withResolvers<string>()
    const timer = setTimeout(() => {
      if (!this.pending.delete(id)) {
        return
      }

      this.withdrawn.add(id)
      reject(new Error('Gateway ticket request timed out'))
    }, 10_000)

    this.pending.set(id, { resolve, reject, timer })
    // Private stdin carries identity as data. EOF also retires the helper if Desktop exits.
    this.child.stdin.write(request)

    return promise
  }

  private receive(data: string): void {
    this.output += data

    if (this.output.length > 65536) {
      this.dispose()

      return
    }

    let end: number

    while ((end = this.output.indexOf('\n')) >= 0) {
      const line = this.output.slice(0, end)
      this.output = this.output.slice(end + 1)

      try {
        const reply = JSON.parse(line)
        const waiter = this.pending.get(reply.id)

        if (!waiter) {
          // A caller that hit its deadline can still be answered later; replies are matched by
          // id, so drop the retired line instead of tearing down the helper every other profile
          // is minting through (#163475). Any other unknown id is protocol drift.
          if (this.withdrawn.delete(reply.id)) {
            continue
          }

          this.dispose()

          return
        }

        this.pending.delete(reply.id)
        clearTimeout(waiter.timer)

        if (typeof reply.ticket === 'string' && reply.ticket) {
          waiter.resolve(reply.ticket)
        } else {
          waiter.reject(
            Object.assign(
              new Error('Gateway ticket bootstrap failed'),
              typeof reply.error === 'string' ? { reason: reply.error } : {}
            )
          )
        }
      } catch {
        this.dispose()

        return
      }
    }
  }

  dispose(): void {
    if (this.closed) {
      return
    }
    this.closed = true

    if (bridges.get(this.key) === this) {
      bridges.delete(this.key)
    }

    for (const waiter of this.pending.values()) {
      clearTimeout(waiter.timer)
      waiter.reject(new Error('Gateway ticket bootstrap failed'))
    }

    this.pending.clear()
    this.child.kill('SIGKILL')
  }
}

export function closeGatewayTicketBridges(): void {
  bridgeGeneration++

  for (const bridge of bridges.values()) {
    bridge.dispose()
  }
}

/** Close the helpers and start none until released: a retried request would otherwise start one again. */
export function holdGatewayTicketBridges(): void {
  bridgesHeld = true
  closeGatewayTicketBridges()
}

export function releaseGatewayTicketBridges(): void {
  bridgesHeld = false
}

interface ResolvedTicketBackend {
  command: string | null
  kind: string
  shell?: boolean
  env?: NodeJS.ProcessEnv
  root?: string
  /** A bundled CLI still launches normally, but ticket minting needs its interpreter. */
  ticketCommand?: string
  ticketEnv?: NodeJS.ProcessEnv
}

const RUNTIME_COMMAND_TIMEOUT_MS = 30_000

const runtimeUnavailable = (message: string) =>
  Object.assign(new Error(message), { reason: TICKET_RUNTIME_UNAVAILABLE })

/** Ask an installation launcher for its interpreter; it owns ABI and store selection. */
function launcherRuntimePython(backend: ResolvedTicketBackend & { root: string }): Promise<string> {
  return new Promise((resolve, reject) => {
    const fail = (detail: string) =>
      reject(
        runtimeUnavailable(`Gateway ticket bootstrap could not resolve the installed Hermes Python runtime: ${detail}`)
      )

    if (!backend.command) {
      return fail('missing launcher command')
    }

    // A .cmd override is a shell backend: quote it as the backend spawn does, or cmd.exe
    // splits a launcher path with a space at the first one (#74064).
    const child = spawn(
      windowsShellCommand(backend.command, Boolean(backend.shell)),
      ['--print-runtime-command'],
      hiddenWindowsChildOptions({
        cwd: backend.root,
        env: { ...process.env, ...backend.env },
        shell: Boolean(backend.shell),
        stdio: ['ignore', 'pipe', 'ignore']
      })
    )

    let output = ''
    const timer = setTimeout(() => child.kill('SIGKILL'), RUNTIME_COMMAND_TIMEOUT_MS)
    child.stdout!.setEncoding('utf8')
    child.stdout!.on('data', data => {
      output += String(data)

      if (output.length > 65536) {
        child.kill('SIGKILL')
      }
    })
    child.on('error', error => {
      clearTimeout(timer)
      fail(error.message)
    })
    child.on('close', code => {
      clearTimeout(timer)

      if (code !== 0) {
        fail(`launcher exited ${code ?? 'without a code'}; refresh this installation's launcher`)

        return
      }

      let command: unknown

      try {
        command = JSON.parse(output)
      } catch {
        fail('launcher did not report a runtime command')

        return
      }

      const python = Array.isArray(command) ? command[0] : undefined

      if (typeof python !== 'string' || !path.isAbsolute(python) || python.includes('\0') || !isFile(python)) {
        fail('launcher reported an invalid runtime command')

        return
      }

      resolve(python)
    })
  })
}

function isFile(candidate: string): boolean {
  try {
    return statSync(candidate).isFile()
  } catch {
    return false
  }
}

/**
 * The helper needs a bare interpreter. A Python backend is one; an installed
 * launcher backend names its own. The helper is stdlib-only, so the checkout on
 * PYTHONPATH is its whole import closure (-P still keeps the cwd out).
 */
function hasBackendCommand(backend: ResolvedTicketBackend): backend is ResolvedTicketBackend & { command: string } {
  return Boolean(backend.command)
}

export async function ticketRuntimeFor(
  backend: ResolvedTicketBackend
): Promise<{ command: string; env?: NodeJS.ProcessEnv }> {
  if (backend.ticketCommand) {
    return { command: backend.ticketCommand, env: { ...backend.env, ...backend.ticketEnv } }
  }

  if (backend.kind === 'python' && !backend.shell && hasBackendCommand(backend)) {
    return backend
  }

  if (backend.kind === 'command' && backend.root) {
    const python = await launcherRuntimePython({ ...backend, root: backend.root })

    return { command: python, env: { ...backend.env, PYTHONPATH: backend.root } }
  }

  throw runtimeUnavailable('Gateway ticket bootstrap requires the installed Hermes Python runtime')
}

/** Mints through the installed runtime, resolved once per bridge generation. `reuse` hands it the backend a
 *  start just resolved, so the first ticket does not repeat that start's runtime probes: on a cold Windows
 *  machine they can outlast the first connection's time limit (#175814). */
export function createGatewayTicketResolver(resolveBackend: () => Promise<ResolvedTicketBackend>, cwd: () => string) {
  let cached: Promise<{ command: string; env?: NodeJS.ProcessEnv }> | undefined
  let cachedGeneration = -1
  let started: undefined | { backend: ResolvedTicketBackend; generation: number }

  const mint = async (endpoint: TicketEndpoint, purpose: GatewayTicketPurpose): Promise<string> => {
    // "Gateway ticket" marks the endpoint stale, so the caller's redial waits for the update to end.
    if (bridgesHeld) {
      throw new Error('Gateway ticket helper is stopped for an update')
    }

    const generation = bridgeGeneration

    if (!cached || cachedGeneration !== generation) {
      cachedGeneration = generation

      const resolved = started?.generation === generation ? Promise.resolve(started.backend) : resolveBackend()

      const flight = resolved.then(ticketRuntimeFor).catch(error => {
        // Whichever backend that was, the next ticket resolves one afresh.
        started = undefined

        if (cached === flight) {
          cached = undefined
        }
        throw error
      })

      cached = flight
    }

    const backend = await cached

    if (generation !== bridgeGeneration) {
      throw new Error('Gateway ticket runtime changed; retry connection')
    }

    return mintGatewayTicketWithPython(backend, cwd(), endpoint, purpose)
  }

  return Object.assign(mint, {
    reuse: (backend: ResolvedTicketBackend): void => {
      started = { backend, generation: bridgeGeneration }
    }
  })
}

export function mintGatewayTicketWithPython(
  backend: { command: string; env?: NodeJS.ProcessEnv },
  cwd: string,
  endpoint: TicketEndpoint,
  purpose: GatewayTicketPurpose
): Promise<string> {
  // Identity travels in each request, never in this env: TICKET_SCRIPT resolves `home` from
  // request['endpoint'] and _session_ticket mints from that home, so neither reads HERMES_HOME.
  // Adding the profile here keyed one helper per profile — a cold Windows CreateProcessW on the
  // UI thread for every profile, every five-minute refresh (#163475).
  const env = { ...process.env, ...backend.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' }

  const key = JSON.stringify([backend.command, cwd, Object.entries(env).sort(([a], [b]) => a.localeCompare(b))])
  let bridge = bridges.get(key)

  if (!bridge) {
    bridge = new TicketBridge(backend.command, cwd, env, key)
    bridges.set(key, bridge)
  }

  return bridge.request(endpoint, purpose)
}
