/**
 * ssh-connection.ts
 *
 * Pure, electron-free OpenSSH ControlMaster connection manager for Desktop SSH
 * remote mode. Uses the system `ssh` client (not a JS SSH library) so it
 * inherits ~/.ssh/config, the agent, jump hosts (ProxyJump), and hardware keys
 * for free — the same rationale as terminal_backends/ssh.py.
 *
 * No `import 'electron'` so it is unit-testable without Electron. main.ts
 * wires it into the electron-coupled lifecycle.
 *
 * Conventions mirrored from terminal_backends/ssh.py:
 *   - ControlMaster=auto + ControlPersist so one TCP/auth handshake is reused
 *     across exec/forward operations.
 *   - Hashed control-socket filename under a short tmpdir to stay under the
 *     104-byte sun_path limit macOS enforces on Unix domain sockets.
 *   - BatchMode=yes for every programmatic invocation — a spawned ssh must
 *     never hang on an interactive prompt (passphrase / 2FA). If auth needs
 *     interactivity we fail fast and tell the user to load the key into their
 *     agent.
 *
 * Host-key policy: StrictHostKeyChecking=accept-new (trust-on-first-use, log
 * the fingerprint), never `no`. A host-key *change* fails closed with the
 * verbatim OpenSSH error surfaced to the UI.
 *
 * Every operation is raced against a hard timeout. A half-open TCP connection
 * after laptop sleep can leave ssh hanging indefinitely rather than erroring;
 * timeout is treated as connection-dead so the caller does a full reconnect
 * rather than retrying in place.
 */

import { spawn } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

import { platformDefaultHermesHome } from './data-paths'
import { type ControlMasterHolders, sharedControlMasterHolders } from './ssh-control-master-holders'
import { createChildLineStream, type RemoteLineStream } from './ssh-line-channel'
import { forgetMaster, rememberMaster, stopMaster } from './ssh-master-processes'

const DEFAULT_CONNECT_TIMEOUT_MS = 15_000
const DEFAULT_EXEC_TIMEOUT_MS = 20_000
const DEFAULT_FORWARD_TIMEOUT_MS = 15_000
// Bounded channel check against an already-established ControlMaster (#178393).
// A live mux answers `exit 0` in tens of milliseconds; a half-open master after
// sleep/wake must fail fast instead of stalling for connect/exec timeouts.
const DEFAULT_MUX_VERIFY_TIMEOUT_MS = 4_000
// Ceiling for configured budgets, matching backend-probes.ts: a typo can't
// hang boot for minutes, and 120s absorbs even lossy cold links.
const MAX_SSH_BUDGET_TIMEOUT_MS = 120_000

/**
 * Turn a `desktop.ssh_connect_timeout` / `desktop.ssh_forward_timeout` value
 * from config.yaml (whole seconds) into a budget in ms. The connect budget is
 * passed to ssh as `-o ConnectTimeout` on the command line, so the user's SSH
 * config file cannot raise it (#132508): these keys are the only knob.
 *
 * Strict on purpose. Only a positive whole number counts; `45s`, `1.5`, `0`
 * and anything else return undefined so the caller keeps the default instead
 * of booting with a budget shorter than the one that was already too short.
 */
function resolveSshBudgetMs(raw: unknown): number | undefined {
  const text = typeof raw === 'number' ? String(raw) : typeof raw === 'string' ? raw.trim() : ''

  if (!/^\d+$/.test(text)) {
    return undefined
  }

  const seconds = Number(text)

  if (!Number.isSafeInteger(seconds) || seconds <= 0) {
    return undefined
  }

  return Math.min(seconds * 1000, MAX_SSH_BUDGET_TIMEOUT_MS)
}

// Remote-side watchdog for probe commands, in seconds. runSsh SIGKILLs the
// LOCAL ssh child on timeout, but the remote command keeps running as an
// orphan (ppid=1) — a hung remote CLI (e.g. a wedged `hermes --version`)
// accumulates orphans that busy-loop (#110478). Kept under
// DEFAULT_EXEC_TIMEOUT_MS so the remote kill lands before the local timeout.
const REMOTE_PROBE_TIMEOUT_SECS = 15
// No-mux tunnels are one `ssh -N -L` child each; a transient child death
// (network blip, sshd restart, laptop resume) used to instantly poison
// isAlive() and cascade upstream into a full teardown that SIGTERM'd a
// healthy backend (#96266). Instead, restart the child a bounded number of
// times; consecutive pre-readiness failures exhaust the budget and only then
// is the connection reported dead.
const DEFAULT_TUNNEL_RESTART_LIMIT = 5
const DEFAULT_TUNNEL_RESTART_DELAY_MS = 1_000
const CONTROL_PERSIST_SECONDS = 300
const CONTROL_FORWARD_KEEPALIVE_MS = Math.min(60_000, Math.floor((CONTROL_PERSIST_SECONDS * 1_000) / 2))

// eslint-disable-next-line no-control-regex -- deliberately reject control chars in ssh targets
const _CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/

// Hostname / IPv4 shape: letters, digits, dots, hyphens, underscores.
const _HOSTNAME_RE = /^[A-Za-z0-9._-]+$/
// IPv6 shape (optionally with a %zone). Loose on purpose — ssh does the real
// parse; this only has to separate "plausible address" from pasted garbage.
const _IPV6_RE = /^[0-9A-Fa-f:.]+(?:%[A-Za-z0-9._-]+)?$/

function validateSshTarget(host, user, port) {
  if (!host || typeof host !== 'string') {
    throw new Error('Unsafe SSH target: host is required.')
  }

  if (host.startsWith('-')) {
    throw new Error(`Unsafe SSH target: host must not start with a dash ("${host}").`)
  }

  if (_CONTROL_CHAR_RE.test(host)) {
    throw new Error('Unsafe SSH target: host contains control characters.')
  }

  if (/\s/.test(host)) {
    throw new Error(
      'Invalid SSH host: contains whitespace. Enter only the destination (user@host or host) — no "ssh " prefix or extra options.'
    )
  }

  if (host.includes(',')) {
    throw new Error(
      `Invalid SSH host "${host}": commas are not valid in a hostname or IP (use dots, e.g. 192.168.1.10).`
    )
  }

  if (host.includes(':')) {
    // Only a bare IPv6 address may contain colons here — ports are parsed off
    // upstream. A single-colon host is almost always "host:port" that failed
    // to parse, or worse, a pasted credential.
    const colons = (host.match(/:/g) || []).length

    if (colons < 2 || !_IPV6_RE.test(host)) {
      // Never echo the suspect segment — it may be a pasted credential.
      throw new Error(
        `Invalid SSH host "${host.split(':')[0]}:<hidden>": unexpected ":" segment. ` +
          'Use host or host:port — and never put a password in the host field; Desktop SSH authenticates with keys.'
      )
    }
  } else if (!_HOSTNAME_RE.test(host)) {
    throw new Error(`Invalid SSH host "${redactSecrets(host)}": not a valid hostname or IP address.`)
  }

  if (user && _CONTROL_CHAR_RE.test(user)) {
    throw new Error('Unsafe SSH target: user contains control characters.')
  }

  if (user && user.startsWith('-')) {
    throw new Error(`Unsafe SSH target: user must not start with a dash ("${user}").`)
  }

  if (user && /[\s@]/.test(user)) {
    throw new Error(
      `Invalid SSH user "${user}": contains whitespace or "@". Enter only the destination (user@host) — no "ssh " prefix.`
    )
  }

  const p = Number(port)

  if (!Number.isInteger(p) || p < 1 || p > 65535) {
    throw new Error(`Unsafe SSH port: ${port} (must be 1-65535).`)
  }
}

function validateKeyPath(keyPath) {
  if (!keyPath) {
    return
  }

  if (_CONTROL_CHAR_RE.test(keyPath)) {
    throw new Error('Unsafe SSH key path: contains control characters.')
  }

  if (keyPath.startsWith('-')) {
    throw new Error(`Unsafe SSH key path: must not start with a dash ("${keyPath}").`)
  }
}

// Token / secret redaction

const _REDACTIONS: Array<[RegExp, string]> = [
  [/(HERMES_DASHBOARD_SESSION_TOKEN=)(\S+)/g, '$1<redacted>'],
  [/(X-Hermes-Session-Token["']?\s*[:=]\s*["']?)([^\s"'&]+)/gi, '$1<redacted>'],
  [/(Authorization["']?\s*:\s*Bearer\s+)(\S+)/gi, '$1<redacted>'],
  [/([?&](?:token|ticket)=)([^\s&"']+)/gi, '$1<redacted>'],
  // Tailscale's browser check: the link signs in whoever opens it first.
  [/(https:\/\/login\.tailscale\.com\/)[^\s"']+/gi, '$1<redacted>'],
  // SSH target with a non-numeric segment where a port belongs
  // (user@host:SECRET or user@host:SECRET:22). A mistyped password in the
  // host field must never reach logs / debug shares verbatim.
  [/(\S+@[^\s:]+):(?!\d+\b)[^\s:]+/g, '$1:<redacted>']
]

function redactSecrets(text) {
  let out = String(text == null ? '' : text)

  for (const [re, repl] of _REDACTIONS) {
    out = out.replace(re, repl)
  }

  return out
}

// Control-socket path

// Hash user@host:port to a short, stable, filesystem-safe socket id — stable
// across reconnects so ControlMaster reuse works, short so the full path stays
// under sun_path's 104-byte limit.
//
// OpenSSH binds a temporary listener at `<ControlPath>.<16 random chars>`.
// The home (and macOS's os.tmpdir()) can be too deep even when the socket
// itself fits sun_path. Windows has no AF_UNIX sun_path limit.
function controlSocketPath(user, host, port, baseDir?, identity: any = {}) {
  const dir = baseDir || defaultControlDir()
  const keyPathIdentity = path.normalize(String(identity.keyPath || ''))

  const parts = [
    identity.ownershipId || '',
    identity.scope || '',
    user || '',
    host,
    Number(port),
    keyPathIdentity,
    identity.effectiveConfigFingerprint || ''
  ]

  const id = crypto.createHash('sha256').update(JSON.stringify(parts)).digest('hex').slice(0, 16)

  return path.join(dir, `${id}.sock`)
}

function shortControlDir(): string {
  // no-tmp: ok — AF_UNIX's short path budget rules out a deep HOME/TMPDIR; the parent and child are checked before use.
  return `/tmp/hermes-ssh-${process.getuid!()}`
}

function defaultControlDir(): string {
  if (process.platform === 'win32') {
    return path.join(os.tmpdir(), 'hermes-desktop-ssh')
  }

  const homeDir = path.join(platformDefaultHermesHome(os.homedir()), 'desktop-ssh')

  // Include the filename and OpenSSH's temporary-listener suffix in the byte budget.
  return Buffer.byteLength(path.join(homeDir, '0123456789abcdef.sock.0123456789abcdef')) <= 104
    ? homeDir
    : shortControlDir()
}

function checkShortControlParent(): void {
  // /tmp can be a symlink on macOS. Inspect its resolved directory before
  // creating anything there; the sticky bit protects an owned child from rename.
  const parent = path.dirname(shortControlDir())
  const st = fs.statSync(fs.realpathSync(parent))

  if (
    !st.isDirectory() ||
    (st.uid !== 0 && st.uid !== process.getuid!()) ||
    ((st.mode & 0o022) !== 0 && (st.mode & 0o1000) === 0)
  ) {
    throw new Error(`Unsafe SSH control parent: ${parent} must be owned by root or this user and sticky if writable.`)
  }
}

// Command construction (pure — the unit tests exercise these directly)

// Mux (POSIX): ControlMaster options so exec/forward share one authenticated
// connection. No-mux (Windows OpenSSH never implemented mux sockets): plain
// per-invocation options — each ssh call authenticates on its own.
function baseSshOptions(controlPath, connectTimeoutMs?) {
  const connectSecs = Math.max(1, Math.round((connectTimeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS) / 1000))

  const mux = controlPath
    ? [
        '-o',
        `ControlPath=${controlPath}`,
        '-o',
        'ControlMaster=auto',
        '-o',
        `ControlPersist=${CONTROL_PERSIST_SECONDS}`
      ]
    : []

  return [
    ...mux,
    '-o',
    'BatchMode=yes',
    '-o',
    'StrictHostKeyChecking=accept-new',
    '-o',
    'ExitOnForwardFailure=yes',
    '-o',
    `ConnectTimeout=${connectSecs}`,
    // Keepalive: send a message every 15s, drop after 3 missed replies (45s)
    // so NAT/firewall timeouts don't silently kill an idle connection.
    '-o',
    'ServerAliveInterval=15',
    '-o',
    'ServerAliveCountMax=3',
    '-o',
    'TCPKeepAlive=yes'
  ]
}

// Non-default port and explicit identity file, shared by exec/master/forward.
function hostArgs({ port, keyPath }: { port?: number | string; keyPath?: string } = {}) {
  const args: string[] = []

  if (port && Number(port) !== 22) {
    args.push('-p', String(port))
  }

  if (keyPath) {
    validateKeyPath(keyPath)
    args.push('-i', keyPath)
  }

  return args
}

function target(user, host) {
  return user ? `${user}@${host}` : host
}

// Quote for the login shell sshd invokes. fish treats `\` inside `'…'`; POSIX
// does not. Close the quote and escape outside it so both decode identically.
function loginShellQuote(value: string) {
  return `'${String(value).replace(/['\\]/g, ch => (ch === `'` ? `'\\''` : `'\\\\'`))}'`
}

const EXEC_OUT_BEGIN = '__HERMES_SSH_OUT_BEGIN__'
const EXEC_OUT_END = '__HERMES_SSH_OUT_END__'

// The one line sshd hands the login shell for a POSIX `script`. tcsh/csh refuse a newline inside
// quotes, so the script travels with `\` and newline escaped and `printf %b` restores it byte for
// byte inside `sh`. `framed` brackets its stdout with EXEC_OUT_BEGIN/END (the begin line after a
// newline, so a banner without one cannot join it) so whatever the login
// shell prints while starting (an `echo` in config.fish, .zshenv, .tcshrc) can be cut away.
function posixExecCommand(script: string, { framed = true }: { framed?: boolean } = {}) {
  const body = framed
    ? `printf '\\n%s\\n' ${EXEC_OUT_BEGIN}\n(\n${script}\n)\n__hrc=$?\nprintf '\\n%s\\n' ${EXEC_OUT_END}\nexit $__hrc`
    : `printf '\\n%s\\n' ${EXEC_OUT_BEGIN}\n${script}`

  // `!` goes as octal too: tcsh/csh run history substitution even inside single quotes.
  const encoded = body.replace(/\\/g, '\\\\').replace(/\n/g, '\\n').replace(/!/g, '\\0041')
  const posixQuoted = `'${encoded.replace(/'/g, `'\\''`)}'`

  return `sh -c ${loginShellQuote(`eval "$(printf %b ${posixQuoted})"`)}`
}

// The framed script's stdout; unframed text (a Windows remote, a killed script) is returned as is.
// With `RequestTTY force` in the user's ssh config every line ends in \r\n.
function unframeExecOutput(stdout: string) {
  for (const eol of ['\n', '\r\n']) {
    const begin = `\n${EXEC_OUT_BEGIN}${eol}`
    const start = stdout.indexOf(begin)
    const body = start + begin.length
    const end = stdout.lastIndexOf(`${eol}${EXEC_OUT_END}${eol}`)

    if (start >= 0 && end >= body) {
      return stdout.slice(body, end)
    }
  }

  return stdout
}

function buildExecArgs(conn, remoteCommand, connectTimeoutMs?) {
  return [
    ...baseSshOptions(conn.controlPath, connectTimeoutMs),
    ...hostArgs(conn),
    '--',
    target(conn.user, conn.host),
    remoteCommand
  ]
}

function buildControlArgs(conn, op, extra: string[] = [], connectTimeoutMs?) {
  return [
    '-O',
    op,
    ...extra,
    ...baseSshOptions(conn.controlPath, connectTimeoutMs),
    ...hostArgs(conn),
    '--',
    target(conn.user, conn.host)
  ]
}

// Opens in flight per ControlPath. Opening is check-then-dial: two connections
// that hash to one ControlPath and open together each find no live master and
// each run `ssh -M -N -f`. OpenSSH gives the socket to one; the other prints
// "ControlSocket already exists, disabling multiplexing" and stays connected as
// a plain `-N` session — no socket to attach to, no ControlPersist timer to
// expire it, so it holds an sshd session on the remote until this machine
// reboots. Enough of them hit the remote's connection limit and every login
// fails with "Connection closed" (#181416). Queued behind the first dial, the
// second opener's liveness check finds that master and attaches to it.
const controlPathOpens = new Map<string, Promise<void>>()

function cancelledOpen(): Error & { kind: string } {
  return Object.assign(new Error('SSH operation was cancelled.'), { kind: 'superseded' })
}

// Wait for `turn`, but stop waiting the moment the caller is cancelled instead
// of holding it behind another dial's connect timeout.
function untilTurn<T>(turn: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) {
    return turn
  }

  if (signal.aborted) {
    return Promise.reject(cancelledOpen())
  }

  const wait = Promise.withResolvers<T>()
  const onAbort = () => wait.reject(cancelledOpen())
  const settle = (fn: (value: T) => void) => (value: T) => {
    signal.removeEventListener('abort', onAbort)
    fn(value)
  }

  signal.addEventListener('abort', onAbort, { once: true })
  turn.then(settle(wait.resolve), settle(wait.reject))

  return wait.promise
}

// One open at a time per ControlPath. A waiter that was cancelled never dials,
// and a failed turn releases the path, so the next opener dials cleanly.
async function serializeOpenPerControlPath<T>(
  controlPath: string,
  { signal }: { signal?: AbortSignal },
  open: () => Promise<T>
): Promise<T> {
  if (signal?.aborted) {
    throw cancelledOpen()
  }

  const ahead = controlPathOpens.get(controlPath) || Promise.resolve()
  const turn = ahead.then(() => {
    if (signal?.aborted) {
      throw cancelledOpen()
    }

    return open()
  })
  const settled = turn.then(
    () => undefined,
    () => undefined
  )
  controlPathOpens.set(controlPath, settled)
  // Release the path when this *turn* settles, not when a cancelled caller
  // stops waiting: openers queued behind a cancelled waiter must still wait for
  // the dial it was queued behind, or they would race it for the socket.
  void settled.then(() => {
    if (controlPathOpens.get(controlPath) === settled) {
      controlPathOpens.delete(controlPath)
    }
  })

  return untilTurn(turn, signal)
}

// Open the master explicitly: `-M -N -f` backgrounds ssh once the master is up,
// so the spawn resolves when the connection is established (or fails fast under
// BatchMode if auth is non-interactive-only).
function buildMasterArgs(conn, connectTimeoutMs?) {
  return [
    '-M',
    '-N',
    '-f',
    ...baseSshOptions(conn.controlPath, connectTimeoutMs),
    ...hostArgs(conn),
    '--',
    target(conn.user, conn.host)
  ]
}

// Interactive `ssh -tt` for the INTERIM remote terminal (SSH mode only). Reuses
// the existing ControlMaster socket so NO new auth handshake happens — the
// master is already open, so this attaches instantly and never prompts.
//
// NOTE(remote-terminal): interim until the dashboard /api/terminal WebSocket
// lands (specs/desktop-remote-terminal.md); delete this path then.
function buildInteractiveSshArgs(conn, remoteCwd, connectTimeoutMs?, remoteCommand?) {
  const args = [
    '-tt',
    ...baseSshOptions(conn.controlPath, connectTimeoutMs),
    ...hostArgs(conn),
    '--',
    target(conn.user, conn.host)
  ]

  if (remoteCommand) {
    args.push(remoteCommand)

    return args
  }

  const cwd = String(remoteCwd || '').trim()

  if (cwd) {
    const q = `'${cwd.replace(/'/g, `'\\''`)}'`
    args.push(`cd ${q} 2>/dev/null; exec "$SHELL" -l`)
  } else {
    args.push('exec "$SHELL" -l')
  }

  return args
}

// Wrap a remote probe command in a POSIX watchdog so a hung remote CLI is
// killed REMOTELY after `timeoutSecs` instead of orphaning when the local ssh
// child is SIGKILLed (#110478). Pure POSIX sh (dash, macOS sh) — deliberately
// not GNU `timeout`, which macOS remotes do not ship.
//
// The wrapped command must be a SINGLE command: the watchdog kills its direct
// child, so the exact invocation that can hang must be the direct child —
// a hung grandchild of a compound wrapper would orphan anyway. (The ownership
// probe nests the watchdog around the inner `serve --help` inside its
// `$( ... )` for this reason; note the load-bearing space in `$( (`.)
// The wrapped command keeps its stdout; the shell exits non-zero when the
// watchdog fires and the probe's existing failure path handles it.
//
// The sleeper's stdio is detached (</dev/null >/dev/null 2>&1): killing the
// sleeper subshell orphans its `sleep` grandchild, and an orphan holding the
// session pipes would keep the ssh channel open until the full timeout even on
// the healthy path. Detached, the orphan is a benign self-reaping `sleep`.
function withRemoteTimeout(remoteCommand, timeoutSecs = REMOTE_PROBE_TIMEOUT_SECS) {
  const secs = Number.isFinite(timeoutSecs) && timeoutSecs > 0 ? Math.floor(timeoutSecs) : REMOTE_PROBE_TIMEOUT_SECS

  // Job control (`set -m`) puts the probe in its own process group so the
  // watchdog can also reach a grandchild left behind by a launcher that runs
  // the CLI without exec. Non-interactive zsh exits when asked to enable
  // monitor mode, so skip that setup there and fall back to killing the direct
  // child. Other shells retain the process-group cleanup where supported.
  return (
    `[ -n "\${ZSH_VERSION-}" ] || set -m 2>/dev/null; (${remoteCommand}) </dev/null & __htp=$!; set +m 2>/dev/null; ` +
    `(sleep ${secs} </dev/null >/dev/null 2>&1; kill -9 -- -$__htp 2>/dev/null; kill -9 $__htp 2>/dev/null) & __htw=$!; ` +
    `wait $__htp; __htrc=$?; ` +
    `kill $__htw 2>/dev/null; wait $__htw 2>/dev/null; ` +
    `exit $__htrc`
  )
}

// Bind the local end to 127.0.0.1 ONLY — never 0.0.0.0 — so the tunnel does not
// re-expose the remote dashboard to the client's LAN.
function forwardSpec(localPort, remotePort, remoteHost = '127.0.0.1') {
  return `127.0.0.1:${localPort}:${remoteHost}:${remotePort}`
}

// Error classification — distinct, actionable messages for the UI

const SSH_ERROR = {
  UNREACHABLE: 'unreachable',
  AUTH_FAILED: 'auth-failed',
  INTERACTIVE_AUTH: 'interactive-auth',
  HOST_KEY_CHANGED: 'host-key-changed',
  TIMEOUT: 'timeout',
  UNKNOWN: 'unknown'
}

// Order matters: the host-key-change banner also contains "WARNING"/"Offending",
// so check it before generic auth.
function classifySshError(stderr) {
  const text = String(stderr || '')

  if (
    /REMOTE HOST IDENTIFICATION HAS CHANGED|Host key verification failed|Offending (?:key|ECDSA|RSA|ED25519)/i.test(
      text
    )
  ) {
    return SSH_ERROR.HOST_KEY_CHANGED
  }

  if (
    /Tailscale SSH requires an additional check|To authenticate, visit:\s*https:\/\/login\.tailscale\.com\//i.test(text)
  ) {
    return SSH_ERROR.INTERACTIVE_AUTH
  }

  // An explicit OpenSSH credential rejection. Match the auth shape
  // ("Permission denied (publickey)"), not a bare "Permission denied":
  // connect(2) also fails with EACCES, and Windows Filtering Platform / a VPN
  // kill-switch renders it as "connect to host <host> port <port>: Permission
  // denied" — connectivity, not credentials (#171516). Checked before the
  // connect branch so a genuine rejection later in ssh's output (multi-address
  // / ProxyJump stderr can carry both) still wins.
  if (/Permission denied\s*[(,]|Too many authentication failures/i.test(text)) {
    return SSH_ERROR.AUTH_FAILED
  }

  // A connect(2) failure is never authentication, whatever errno renders as.
  // "Permission denied" (EACCES) and "Operation not permitted" (EPERM) join
  // the ordinary transport errors here (#171516).
  if (/connect to host \S+ port \d+: (?:Permission denied|Operation not permitted)/i.test(text)) {
    return SSH_ERROR.UNREACHABLE
  }

  if (
    /Permission denied|Too many authentication failures|no matching host key|publickey|password|keyboard-interactive/i.test(
      text
    )
  ) {
    return SSH_ERROR.AUTH_FAILED
  }

  if (
    /Could not resolve hostname|Connection refused|Connection timed out|No route to host|Network is unreachable|Operation timed out|port \d+: Connection/i.test(
      text
    )
  ) {
    return SSH_ERROR.UNREACHABLE
  }

  return SSH_ERROR.UNKNOWN
}

function sshErrorMessage(kind, conn, rawStderr?) {
  const host = target(conn.user, conn.host)
  const stderr = redactSecrets(rawStderr)

  switch (kind) {
    case SSH_ERROR.HOST_KEY_CHANGED:
      return (
        `The host key for ${host} has CHANGED since you last connected. ` +
        `This could be a man-in-the-middle attack, or the server was reinstalled. ` +
        `SSH refused to connect. Verify the change is expected, then remove the old key ` +
        `with \`ssh-keygen -R ${conn.host}\` and reconnect.\n\n${String(stderr || '').trim()}`
      )

    case SSH_ERROR.AUTH_FAILED:
      return (
        `SSH authentication to ${host} failed. Desktop runs ssh non-interactively ` +
        `(BatchMode), so a key requiring a passphrase or 2FA must be loaded into your ` +
        `ssh-agent first (e.g. \`ssh-add ~/.ssh/id_ed25519\`), or set an IdentityFile in ` +
        `~/.ssh/config. Original error: ${String(stderr || '').trim()}`
      )
    case SSH_ERROR.INTERACTIVE_AUTH: {
      const portArg = conn.port && conn.port !== 22 ? ` -p ${conn.port}` : ''

      return (
        `Tailscale SSH requires an interactive browser check for ${host}. ` +
        `Hermes Desktop runs SSH non-interactively. In Terminal, run ` +
        `\`ssh${portArg} ${host} true\`, complete the browser check, then retry. ` +
        `If checks recur, use a key-authenticated OpenSSH route or adjust the tailnet SSH check policy.`
      )
    }

    case SSH_ERROR.UNREACHABLE:
      return `Could not reach ${host} over SSH. Check the host, port, and your network. Original error: ${String(stderr || '').trim()}`

    case SSH_ERROR.TIMEOUT:
      return `SSH operation to ${host} timed out. The connection may be half-open (e.g. after sleep); reconnecting.`

    default:
      return `SSH error connecting to ${host}: ${String(stderr || '').trim() || 'unknown failure'}`
  }
}

// Spawn helper — runs an ssh invocation, races it against a hard timeout

// Resolves { code, signal, stdout, stderr }. `signal` is Node's close signal
// (null on a normal exit). On timeout the child is SIGKILLed and the promise
// rejects with err.kind = TIMEOUT. `spawnFn` is injectable for tests; `command`
// is the ssh client binary (resolveSshBinary; bare `ssh` by default).
function runSsh(args, { timeoutMs, spawnFn = spawn, command = 'ssh', stdin = 'ignore', stdinData, signal }: any = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      const error: any = new Error('SSH operation was cancelled.')
      error.kind = 'superseded'
      reject(error)

      return
    }

    const useStdinPipe = stdinData != null || stdin !== 'ignore'
    // Each real POSIX SSH invocation owns a fresh process group. A cancelled
    // handshake can leave a ProxyCommand running if only ssh itself is killed.
    const ownsGroup = process.platform !== 'win32' && spawnFn === spawn
    let child

    try {
      child = spawnFn(command, args, {
        stdio: [useStdinPipe ? 'pipe' : 'ignore', 'pipe', 'pipe'],
        ...(ownsGroup ? { detached: true } : {})
      })
    } catch (error) {
      reject(error)

      return
    }

    if (stdinData != null && child.stdin) {
      child.stdin.end(stdinData)
    }

    let stdout = ''
    let stderr = ''
    let settled = false

    const stop = () => {
      try {
        if (ownsGroup) {
          // Never signal a group after its leader has exited: a successful
          // ControlPersist master is intentional, and the PID can be reused.
          if (child.pid && child.exitCode === null && child.signalCode === null) {
            process.kill(-child.pid, 'SIGKILL')
          }
        } else {
          child.kill('SIGKILL')
        }
      } catch {
        // already gone
      }
    }

    const timer: any = setTimeout(() => {
      if (settled) {
        return
      }

      settled = true

      stop()

      const err: any = new Error(`ssh timed out after ${timeoutMs}ms`)
      err.kind = SSH_ERROR.TIMEOUT
      // Keep only a safe classification of buffered stderr. Tailscale's
      // browser-check line carries a one-time URL that must not escape through
      // Desktop errors or lifecycle logs.
      err.stderrKind = classifySshError(stderr)
      signal?.removeEventListener('abort', onAbort)
      reject(err)
    }, timeoutMs)

    const onAbort = () => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)

      stop()

      const error: any = new Error('SSH operation was cancelled.')
      error.kind = 'superseded'
      reject(error)
    }

    signal?.addEventListener('abort', onAbort, { once: true })

    if (signal?.aborted) {
      onAbort()
    }

    child.stdout?.on('data', d => {
      stdout += d.toString()
    })
    child.stderr?.on('data', d => {
      stderr += d.toString()
    })
    child.on('error', error => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      reject(error)
    })
    child.on('close', (code, closeSignal) => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      resolve({ code, signal: closeSignal || null, stdout, stderr, group: ownsGroup ? child.pid : undefined })
    })
  })
}

function sshCloseSignal(value) {
  if (!value || typeof value === 'string') {
    return null
  }

  return typeof value.signal === 'string' && value.signal ? value.signal : null
}

function sshCloseStderr(value) {
  if (typeof value === 'string') {
    return value
  }

  if (value && typeof value.stderr === 'string') {
    return value.stderr
  }

  return value?.message || ''
}

// A normal exit is code 0 and no close signal. A signal death is not success,
// even when the caller would otherwise treat a null code as a plain failure.
function sshCloseOk(result) {
  return Boolean(result) && !sshCloseSignal(result) && result.code === 0
}

function stopTunnelChild(child, timeoutMs = 5_000) {
  if (!child || child.exitCode != null || child.signalCode != null) {
    return Promise.resolve()
  }

  return new Promise<void>((resolve, reject) => {
    let settled = false

    const finish = (error?: unknown) => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      child.off?.('exit', onExit)
      child.off?.('error', onError)
      error ? reject(error) : resolve()
    }

    const onExit = () => finish()
    const onError = error => finish(error)
    const timer = setTimeout(() => finish(new Error('SSH tunnel did not exit after termination.')), timeoutMs)
    child.once('exit', onExit)
    child.once('error', onError)

    try {
      if (!child.kill()) {
        finish(new Error('SSH tunnel termination was refused.'))
      }
    } catch (error) {
      finish(error)
    }
  })
}

function resolveMuxTimeouts(connectTimeoutMs: number, opts: any): { controlSocketTimeoutMs: number; muxVerifyTimeoutMs: number } {
  const muxVerifyTimeoutMs =
    opts.muxVerifyTimeoutMs ??
    (opts.connectTimeoutMs !== undefined && opts.connectTimeoutMs > DEFAULT_CONNECT_TIMEOUT_MS
      ? opts.connectTimeoutMs
      : DEFAULT_MUX_VERIFY_TIMEOUT_MS)
  return {
    controlSocketTimeoutMs: Math.min(connectTimeoutMs, opts.muxVerifyTimeoutMs ?? DEFAULT_MUX_VERIFY_TIMEOUT_MS),
    muxVerifyTimeoutMs
  }
}

// SshConnection — the public manager

class SshConnection {
  host: string
  user: string
  port: number
  keyPath: string
  controlPath: string
  readonly connectionKey: string
  /** ssh client binary every spawn uses (resolveSshBinary; bare `ssh` by default). */
  sshBinary: string
  _spawnFn: any
  _log: (msg: string) => void
  _connectTimeoutMs: number
  _execTimeoutMs: number
  _forwardTimeoutMs: number
  _muxVerifyTimeoutMs: number
  _controlSocketTimeoutMs: number
  _tunnelRestartLimit: number
  _tunnelRestartDelayMs: number
  _opened: boolean
  _mux: boolean
  _posixRemote: boolean | null = null
  _tunnels: Map<string, any>
  _controlMasters: ControlMasterHolders
  _forwardedSpecs: Set<string>
  _lineStreams: Set<RemoteLineStream>
  _closed = false
  _controlKeepaliveTimer: ReturnType<typeof setInterval> | null

  constructor(cfg, opts: any = {}) {
    if (!cfg || !cfg.host) {
      throw new Error('SshConnection requires a host.')
    }

    const port = cfg.port ? Number(cfg.port) : 22
    validateSshTarget(cfg.host, cfg.user || '', port)

    if (cfg.keyPath) {
      validateKeyPath(cfg.keyPath)
    }

    this.host = cfg.host
    this.user = cfg.user || ''
    this.port = port
    this.keyPath = cfg.keyPath || ''
    // Windows OpenSSH has no ControlMaster (mux sockets were never implemented
    // on Win32) — fall back to one ssh invocation per operation and a
    // persistent `ssh -N -L` child per tunnel. Empty controlPath routes the
    // pure builders onto their no-mux form.
    this._mux = opts.mux ?? process.platform !== 'win32'
    // The control socket identity still distinguishes targets on non-mux transports.
    this.connectionKey = controlSocketPath(this.user, this.host, this.port, opts.controlDir, {
      keyPath: this.keyPath,
      ownershipId: opts.ownershipId,
      scope: opts.scope,
      effectiveConfigFingerprint: opts.effectiveConfigFingerprint
    })
    this.controlPath = this._mux ? this.connectionKey : ''
    this._tunnels = new Map()
    this._controlMasters = opts.controlMasterHolders || sharedControlMasterHolders
    this._forwardedSpecs = new Set()
    this._lineStreams = new Set()

    this._spawnFn = opts.spawnFn || spawn
    this.sshBinary = opts.sshBinary || 'ssh'

    this._log = typeof opts.rememberLog === 'function' ? opts.rememberLog : () => {}
    this._connectTimeoutMs = opts.connectTimeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS
    this._execTimeoutMs = opts.execTimeoutMs ?? DEFAULT_EXEC_TIMEOUT_MS
    this._forwardTimeoutMs = opts.forwardTimeoutMs ?? DEFAULT_FORWARD_TIMEOUT_MS
    ;({ controlSocketTimeoutMs: this._controlSocketTimeoutMs, muxVerifyTimeoutMs: this._muxVerifyTimeoutMs } =
      resolveMuxTimeouts(this._connectTimeoutMs, opts))
    this._tunnelRestartLimit = opts.tunnelRestartLimit ?? DEFAULT_TUNNEL_RESTART_LIMIT
    this._tunnelRestartDelayMs = opts.tunnelRestartDelayMs ?? DEFAULT_TUNNEL_RESTART_DELAY_MS
    this._controlKeepaliveTimer = null
    this._opened = false
  }

  // Lifecycle logging — ALWAYS through redaction.
  _logLine(msg) {
    this._log(redactSecrets(`[ssh] ${msg}`))
  }

  _fail(stderrOrErr, fallbackKind = SSH_ERROR.UNKNOWN) {
    if (stderrOrErr?.kind === 'superseded') {
      return stderrOrErr
    }

    if (stderrOrErr && stderrOrErr.kind === SSH_ERROR.TIMEOUT) {
      const kind =
        stderrOrErr.stderrKind === SSH_ERROR.INTERACTIVE_AUTH ? SSH_ERROR.INTERACTIVE_AUTH : SSH_ERROR.TIMEOUT

      const err: any = new Error(sshErrorMessage(kind, this))
      err.kind = kind

      return err
    }

    const closeSignal = sshCloseSignal(stderrOrErr)
    const stderr = sshCloseStderr(stderrOrErr)

    // A signal death with empty stderr is a local process death, not proof the
    // host was unreachable. Callers that pass UNREACHABLE as the empty-stderr
    // fallback must not win here.
    if (closeSignal && !String(stderr).trim()) {
      const detail = `ssh process exited from signal ${closeSignal}`
      const err: any = new Error(sshErrorMessage(SSH_ERROR.UNKNOWN, this, detail))
      err.kind = SSH_ERROR.UNKNOWN
      err.signal = closeSignal

      return err
    }

    const kind = stderr ? classifySshError(stderr) : fallbackKind
    const err: any = new Error(sshErrorMessage(kind, this, stderr))
    err.kind = kind

    if (closeSignal) {
      err.signal = closeSignal
    }

    return err
  }

  // The classified error only reaches the caller (the renderer shows friendly
  // copy for its kind), so record what ssh actually did — exit code, close
  // signal, stderr — in desktop.log. Without it a connect that dies right after
  // TCP setup leaves nothing to diagnose it by (#80836).
  _connectFailed(raw) {
    const err = this._fail(raw, SSH_ERROR.UNREACHABLE)

    if (err?.kind !== 'superseded') {
      const code = raw && typeof raw === 'object' && 'code' in raw ? String(raw.code) : '?'
      // A browser challenge can include a one-time URL even when ssh exits immediately.
      const stderr = err.kind === SSH_ERROR.INTERACTIVE_AUTH
        ? '(interactive check required)'
        : String(sshCloseStderr(raw)).trim().slice(-500) || '(empty)'

      this._logLine(
        `connect to ${target(this.user, this.host)}:${this.port} failed ` +
          `(kind=${err.kind}, exit=${code}, signal=${sshCloseSignal(raw) || 'none'}): ${stderr}`
      )
    }

    return err
  }

  // Open the connection. Mux: start the persistent ControlMaster (idempotent —
  // a live master is a no-op). No-mux: there is no master; validate auth +
  // reachability with a one-shot `ssh true` so failures classify identically.
  async open({ signal }: any = {}) {
    this._closed = false

    if (!this._mux) {
      return this._open({ signal })
    }

    // Claim the socket before dialing: a stale connection closing while this
    // one is still attaching must not exit the master out from under it.
    this._controlMasters.acquire(this.controlPath, this)

    try {
      await serializeOpenPerControlPath(this.controlPath, { signal }, () => this._open({ signal }))
    } catch (error) {
      // Cancelled right after the dial succeeded: the caller gives up on this connection, so its master
      // is stopped here or never.
      if (signal?.aborted && this._opened) {
        await this.close()
      }

      this._controlMasters.release(this.controlPath, this)
      throw error
    }
  }

  async _open({ signal }: any = {}) {
    if (this._mux) {
      const controlDir = path.dirname(this.controlPath)

      if (process.platform !== 'win32' && controlDir === shortControlDir()) {
        checkShortControlParent()
      }

      fs.mkdirSync(controlDir, { recursive: true, mode: 0o700 })

      if (process.platform !== 'win32') {
        const st = fs.lstatSync(controlDir)

        if (st.isSymbolicLink() || !st.isDirectory() || st.uid !== process.getuid!()) {
          throw new Error(`Unsafe SSH control dir: ${controlDir} is not a directory owned by this user (no symlinks).`)
        }

        if ((st.mode & 0o777) !== 0o700) {
          fs.chmodSync(controlDir, 0o700)
        }
      }
    }

    // Without a master, isAlive() would repeat the one-shot exec below and discard its error.
    if (this._mux && (await this.isAlive({ signal }))) {
      // -O check passing is not proof the master works: a ControlPersist master
      // can survive a failed teardown with wedged channels (observed on macOS
      // after a mode switch — check succeeds, every exec times out). Verify with
      // a real exec before trusting it; on failure, evict and dial fresh.
      await this._noteMaster()

      if (await this._verifyMuxChannel({ signal })) {
        this._opened = true

        return
      }

      this._logLine('existing control master failed exec verification; evicting stale master')
      await this._evictStaleMaster()
    }

    if (!this._mux) {
      this._logLine(`connecting (no-mux) to ${target(this.user, this.host)}:${this.port}`)
      let result

      try {
        result = await runSsh(buildExecArgs(this, 'exit 0', this._connectTimeoutMs), {
          timeoutMs: this._connectTimeoutMs,
          spawnFn: this._spawnFn,
          command: this.sshBinary,
          signal
        })
      } catch (error) {
        throw this._connectFailed(error)
      }

      if (!sshCloseOk(result)) {
        throw this._connectFailed(result)
      }

      this._opened = true
      this._logLine('connection verified (no-mux; per-operation ssh)')

      return
    }

    const args = buildMasterArgs(this, this._connectTimeoutMs)
    this._logLine(`opening control master to ${target(this.user, this.host)}:${this.port}`)
    let result

    try {
      result = await runSsh(args, {
        timeoutMs: this._connectTimeoutMs,
        spawnFn: this._spawnFn,
        command: this.sshBinary,
        signal
      })
    } catch (error) {
      throw this._connectFailed(error)
    }

    if (!sshCloseOk(result)) {
      throw this._connectFailed(result)
    }

    // Before the next wait: a close() that comes meanwhile has a running master to stop.
    this._opened = true
    await this._noteMaster(result.group)
    this._logLine('control master established')
  }

  // Liveness. Mux: `-O check` against the master socket; pass `verifyMux: true`
  // before reusing a cached master (e.g. after sleep/wake) so a half-open
  // ControlMaster that still answers `-O check` locally is caught by a bounded
  // remote exec instead of stalling the caller's first real command (#178393).
  // No-mux: a cheap one-shot exec — "alive" means "we can still authenticate and run".
  async isAlive({ signal, verifyMux = false }: any = {}) {
    if ([...this._tunnels.values()].some(tunnel => tunnel.alive === false)) {
      return false
    }

    const args = this._mux
      ? buildControlArgs(this, 'check', [], this._connectTimeoutMs)
      : buildExecArgs(this, 'exit 0', this._connectTimeoutMs)

    try {
      const result: any = await runSsh(args, {
        timeoutMs: this._connectTimeoutMs,
        spawnFn: this._spawnFn,
        command: this.sshBinary,
        signal
      })

      if (!sshCloseOk(result)) {
        return false
      }

      return verifyMux && this._mux ? this._verifyMuxChannel({ signal }) : true
    } catch (error: any) {
      if (error?.kind === 'superseded') {
        throw error
      }

      return false
    }
  }

  // `ssh -O forward` does not keep a ControlPersist master busy by itself.
  // Refresh the mux while Desktop owns local forwards so the 300s idle timer
  // cannot silently remove their listener sockets. The finite persist timeout
  // still cleans up an orphaned master if Desktop crashes.
  _startControlKeepalive() {
    if (!this._mux || this._controlKeepaliveTimer || this._forwardedSpecs.size === 0) {
      return
    }

    this._controlKeepaliveTimer = setInterval(() => {
      // Remote liveness owns reconnect/teardown. Keep refreshing through a
      // transient failed check rather than turning one timeout into expiry.
      void this.isAlive()
    }, CONTROL_FORWARD_KEEPALIVE_MS)
    this._controlKeepaliveTimer.unref?.()
  }

  _stopControlKeepalive() {
    if (!this._controlKeepaliveTimer) {
      return
    }

    clearInterval(this._controlKeepaliveTimer)
    this._controlKeepaliveTimer = null
  }

  // A real exec through the master (`exit 0` works under POSIX shells and
  // cmd.exe); a wedged or half-open mux hangs to the bounded verify timeout.
  async _verifyMuxChannel({ signal }: any = {}) {
    try {
      const result: any = await runSsh(buildExecArgs(this, 'exit 0', this._connectTimeoutMs), {
        timeoutMs: Math.min(this._connectTimeoutMs, this._muxVerifyTimeoutMs),
        spawnFn: this._spawnFn,
        command: this.sshBinary,
        signal
      })

      return sshCloseOk(result)
    } catch (error: any) {
      if (error?.kind === 'superseded') {
        throw error
      }

      return false
    }
  }

  // Record which processes answer on this socket while the master still says so itself (`-O check` names its pid).
  async _noteMaster(dialGroup?: number) {
    if (process.platform === 'win32' || this._spawnFn !== spawn) {
      return
    }

    try {
      const check: any = await runSsh(buildControlArgs(this, 'check', [], this._connectTimeoutMs), {
        timeoutMs: this._controlSocketTimeoutMs,
        command: this.sshBinary
      })

      const pid = Number(/\(pid=(\d+)\)/.exec(check.stderr)?.[1])

      if (pid > 0) {
        await rememberMaster(this.controlPath, pid, dialGroup)
      }
    } catch (error: any) {
      this._logLine(`could not record the control master process: ${error.message}`)
    }
  }

  async _stopStuckMaster() {
    try {
      const stopped = await stopMaster(this.controlPath)

      if (stopped > 0) {
        this._logLine(`stopped a control master that did not answer (${stopped} process(es))`)
      }
    } catch (error: any) {
      this._logLine(`could not look for a stuck control master: ${error.message}`)
    }
  }

  // -O exit (best-effort) then drop the socket so ControlMaster=auto cannot
  // re-attach to the corpse. A master that does not take the exit is stopped by
  // process: without its socket nothing could ever reach it again (#181631).
  async _evictStaleMaster() {
    const stop = async () => {
      // Another connection may still be running a command through this master.
      if (this._controlMasters.count(this.controlPath) <= 1) {
        await this._stopStuckMaster()
      }
    }

    try {
      const result = await runSsh(buildControlArgs(this, 'exit', [], this._connectTimeoutMs), {
        timeoutMs: this._controlSocketTimeoutMs,
        spawnFn: this._spawnFn,
        command: this.sshBinary
      })

      if (!sshCloseOk(result)) {
        await stop()
      }
    } catch {
      await stop()
    }

    try {
      fs.unlinkSync(this.controlPath)
    } catch (error: any) {
      if (error?.code !== 'ENOENT') {
        this._logLine(`could not remove stale control socket (${error.code}); a fresh master may not dial`)
      }
    }
  }

  // One-shot remote command over the control connection. Resolves stdout;
  // rejects with a classified error on non-zero exit or timeout.
  //
  // sshd hands the command to the user's LOGIN shell. Payloads are POSIX sh (fish
  // rejects `help="$(…)"`, tcsh a quoted newline), so Linux/Darwin remotes get them
  // as posixExecCommand and only the payload's own stdout comes back; Windows stays raw.
  async exec(remoteCommand, { timeoutMs, stdinData }: any = {}) {
    if (this._posixRemote === null) {
      try {
        const probe: any = await runSsh(buildExecArgs(this, 'uname -s', this._connectTimeoutMs), {
          timeoutMs: timeoutMs ?? this._execTimeoutMs,
          spawnFn: this._spawnFn,
          command: this.sshBinary
        })

        if (probe.code !== 255) {
          // The answer ends the output: anything the login shell printed while starting precedes it,
          // with or without a newline of its own.
          this._posixRemote = probe.code === 0 && /(Linux|Darwin)$/.test(String(probe.stdout || '').trim())
        }
      } catch {
        // transport failure: leave uncached, send this payload raw
      }
    }

    const posix = Boolean(this._posixRemote)
    const command = posix ? posixExecCommand(remoteCommand) : remoteCommand
    const args = buildExecArgs(this, command, this._connectTimeoutMs)
    let result

    try {
      result = await runSsh(args, {
        timeoutMs: timeoutMs ?? this._execTimeoutMs,
        spawnFn: this._spawnFn,
        command: this.sshBinary,
        ...(stdinData != null ? { stdinData } : {})
      })
    } catch (error) {
      throw this._fail(error)
    }

    if (!sshCloseOk(result)) {
      throw this._fail(result)
    }

    return posix ? unframeExecOutput(result.stdout) : result.stdout
  }

  // One long-lived remote command whose stdin/stdout carry lines (`hermes gateway tickets --serve`),
  // over the same control connection and login-shell wrapping as exec. It is not retried here: the
  // caller's line channel reopens it. close() ends every stream still open.
  openLines(remoteCommand: string): RemoteLineStream {
    // A closed transport is discarded: nothing may start another remote command through it.
    if (this._closed) {
      throw Object.assign(new Error('SSH connection is closed'), { kind: 'closed' })
    }

    // Lines before EXEC_OUT_BEGIN are the login shell's own startup output, never the command's.
    const posix = Boolean(this._posixRemote)
    const command = posix ? posixExecCommand(remoteCommand, { framed: false }) : remoteCommand

    const child = this._spawnFn(this.sshBinary, buildExecArgs(this, command, this._connectTimeoutMs), {
      stdio: ['pipe', 'pipe', 'pipe']
    })

    const stream = createChildLineStream(child, {
      redact: redactSecrets,
      startMarker: posix ? EXEC_OUT_BEGIN : undefined
    })
    this._lineStreams.add(stream)
    stream.onClose(() => this._lineStreams.delete(stream))

    return stream
  }

  // Spawn one persistent `ssh -N -L` child for a no-mux tunnel and wait for it
  // to confirm local forwarding on stderr. Resolves once ready. Rejects on a
  // pre-readiness death or confirmation timeout, with the captured stderr on
  // `error.tunnelStderr` so the caller can classify auth/bind failures. After
  // readiness, a child death is a tunnel FLAP: it is routed into
  // _handleNoMuxTunnelFlap (bounded restart) instead of poisoning isAlive()
  // outright — the old instant-poison path is how a ~10s local tunnel blip
  // cascaded into SIGTERM of a healthy backend (#96266).
  _startNoMuxTunnelChild(tunnel: any, spec: string, args: string[], localPort: number | string) {
    return new Promise<void>((resolve, reject) => {
      const child = this._spawnFn(this.sshBinary, args, { stdio: ['ignore', 'ignore', 'pipe'] })
      tunnel.child = child
      let stderr = ''
      let readyConfirmed = false
      let settled = false
      let downHandled = false

      const readyTimeout: any = setTimeout(() => {
        finishFail(new Error('tunnel did not confirm local forwarding'))
      }, this._forwardTimeoutMs)

      readyTimeout.unref?.()

      const finishOk = () => {
        if (settled) {
          return
        }

        settled = true
        clearTimeout(readyTimeout)
        resolve()
      }

      const finishFail = (error: any) => {
        if (settled) {
          return
        }

        settled = true
        clearTimeout(readyTimeout)
        error.tunnelStderr = stderr
        reject(error)
      }

      const onDown = (cause: string, error: any) => {
        if (!readyConfirmed) {
          tunnel.alive = tunnel.child === child ? false : tunnel.alive
          finishFail(error)

          return
        }

        if (downHandled || tunnel.child !== child) {
          return
        }

        downHandled = true
        this._handleNoMuxTunnelFlap(tunnel, spec, args, localPort, cause)
      }

      const readyPattern = new RegExp(`Local forwarding listening on .* port ${localPort}\\b`)
      child.stderr?.on('data', (d: any) => {
        if (readyConfirmed) {
          return
        }

        stderr = `${stderr}${String(d)}`.slice(-16_384)

        if (readyPattern.test(stderr)) {
          readyConfirmed = true
          finishOk()
        }
      })
      child.on('error', (error: any) => onDown(`tunnel process failed (${error?.message || error})`, error))
      child.on('exit', (code: any) =>
        onDown(`tunnel process exited with code ${code}`, new Error(`tunnel process exited with code ${code}`))
      )
      child.on('close', (code: any) =>
        onDown(`tunnel process closed with code ${code}`, new Error(`tunnel process closed with code ${code}`))
      )
    })
  }

  // A ready no-mux tunnel child died. Deliberate teardown (cancelForward /
  // close) and superseded tunnels stay dead; otherwise restart the child up to
  // the bounded budget, and only mark the tunnel (and thus the connection)
  // unhealthy once the budget is exhausted. The budget is cumulative per
  // forward — a tunnel that keeps dying immediately after confirming readiness
  // must not restart forever.
  _handleNoMuxTunnelFlap(tunnel: any, spec: string, args: string[], localPort: number | string, cause: string) {
    if (tunnel.stopping || this._tunnels.get(spec) !== tunnel) {
      tunnel.alive = false

      return
    }

    if (tunnel.restarts >= this._tunnelRestartLimit) {
      tunnel.alive = false
      this._logLine(
        `tunnel 127.0.0.1:${localPort} down (${cause}); restart budget exhausted (${this._tunnelRestartLimit})`
      )

      return
    }

    tunnel.restarts += 1
    this._logLine(
      `tunnel 127.0.0.1:${localPort} flapped (${cause}); restarting ` +
        `(${tunnel.restarts}/${this._tunnelRestartLimit}) in ${this._tunnelRestartDelayMs}ms`
    )

    const timer: any = setTimeout(() => {
      tunnel.restartTimer = null

      if (tunnel.stopping || this._tunnels.get(spec) !== tunnel) {
        tunnel.alive = false

        return
      }

      this._startNoMuxTunnelChild(tunnel, spec, args, localPort).then(
        () => {
          tunnel.alive = true
          this._logLine(`tunnel 127.0.0.1:${localPort} restarted`)
        },
        (error: any) => {
          // A restart that never confirmed readiness may leave its child
          // running; stop it before deciding whether to retry.
          void Promise.resolve(stopTunnelChild(tunnel.child)).catch(() => undefined)
          this._handleNoMuxTunnelFlap(tunnel, spec, args, localPort, `restart failed: ${error?.message || error}`)
        }
      )
    }, this._tunnelRestartDelayMs)

    timer.unref?.()
    tunnel.restartTimer = timer
  }

  // Establish a local→remote forward. Mux: `-O forward` against the master.
  // No-mux: spawn a persistent `ssh -N -L` child that IS the tunnel; ready when
  // the local port accepts. A child dying AFTER readiness is a tunnel flap and
  // is restarted with a bounded budget (#96266); only an exhausted budget (or
  // a deliberate cancel/close) marks the connection unhealthy for isAlive().
  async forward(localPort, remotePort, remoteHost = '127.0.0.1') {
    const spec = forwardSpec(localPort, remotePort, remoteHost)
    this._logLine(`forwarding 127.0.0.1:${localPort} -> ${remoteHost}:${remotePort}`)

    if (!this._mux) {
      const args = [
        ...baseSshOptions('', this._connectTimeoutMs),
        ...hostArgs(this),
        '-v',
        '-N',
        '-L',
        spec,
        '--',
        target(this.user, this.host)
      ]

      const tunnel: any = { alive: true, child: null, restarts: 0, restartTimer: null, stopping: false }
      this._tunnels.set(spec, tunnel)

      try {
        await this._startNoMuxTunnelChild(tunnel, spec, args, localPort)
      } catch (error: any) {
        try {
          await stopTunnelChild(tunnel.child)
          this._tunnels.delete(spec)
        } catch (stopError) {
          throw this._fail(stopError, SSH_ERROR.UNKNOWN)
        }

        throw this._fail(error?.tunnelStderr || error, SSH_ERROR.UNKNOWN)
      }

      return
    }

    const args = buildControlArgs(this, 'forward', ['-L', spec], this._connectTimeoutMs)
    let result

    try {
      result = await runSsh(args, {
        timeoutMs: this._forwardTimeoutMs,
        spawnFn: this._spawnFn,
        command: this.sshBinary
      })
    } catch (error) {
      throw this._fail(error)
    }

    if (!sshCloseOk(result)) {
      throw this._fail(result)
    }

    this._forwardedSpecs.add(spec)
    this._startControlKeepalive()
  }

  // Cancel a previously-established forward. Best-effort: a failure here is
  // logged but not thrown (close tears everything down anyway).
  async cancelForward(localPort, remotePort, remoteHost = '127.0.0.1') {
    const spec = forwardSpec(localPort, remotePort, remoteHost)

    if (!this._mux) {
      const tunnel = this._tunnels.get(spec)

      if (tunnel) {
        tunnel.stopping = true
        tunnel.alive = false

        if (tunnel.restartTimer) {
          clearTimeout(tunnel.restartTimer)
          tunnel.restartTimer = null
        }

        await stopTunnelChild(tunnel.child)
        this._tunnels.delete(spec)
        this._logLine(`cancelled forward 127.0.0.1:${localPort}`)
      }

      return
    }

    const args = buildControlArgs(this, 'cancel', ['-L', spec], this._connectTimeoutMs)

    try {
      await runSsh(args, { timeoutMs: this._forwardTimeoutMs, spawnFn: this._spawnFn, command: this.sshBinary })
      this._logLine(`cancelled forward 127.0.0.1:${localPort}`)
    } catch (error: any) {
      this._logLine(`cancelForward failed (ignored): ${error.message}`)
    } finally {
      this._forwardedSpecs.delete(spec)

      if (this._forwardedSpecs.size === 0) {
        this._stopControlKeepalive()
      }
    }
  }

  // Tear down. Mux: exit the master (drops every forward with it) unless
  // another connection still holds the same ControlPath — then only release
  // this connection's claim (#97264). No-mux: kill the tunnel children.
  // Best-effort; never throws.
  async close() {
    this._closed = true
    this._stopControlKeepalive()
    this._forwardedSpecs.clear()
    await Promise.allSettled([...this._lineStreams].map((stream: RemoteLineStream) => stream.close()))
    this._lineStreams.clear()
    const action = this._mux ? this._controlMasters.release(this.controlPath, this) : 'exit-master'

    if (!this._opened) {
      return
    }

    if (!this._mux) {
      for (const [spec, tunnel] of this._tunnels) {
        tunnel.stopping = true
        tunnel.alive = false

        if (tunnel.restartTimer) {
          clearTimeout(tunnel.restartTimer)
          tunnel.restartTimer = null
        }

        await stopTunnelChild(tunnel.child)
        this._tunnels.delete(spec)
      }

      this._opened = false
      this._logLine('connection closed (no-mux tunnels killed)')

      return
    }

    if (action === 'release-only') {
      this._opened = false
      this._logLine(
        `control master left running: ${this._controlMasters.count(this.controlPath)} other connection(s) still use it`
      )

      return
    }

    // In this socket's queue: a connection that opens now dials after the old master is gone, not into its teardown.
    await serializeOpenPerControlPath(this.controlPath, {}, () => this._exitMaster())
    this._opened = false
  }

  async _exitMaster() {
    if (this._controlMasters.count(this.controlPath) > 0) {
      return
    }

    const args = buildControlArgs(this, 'exit', [], this._connectTimeoutMs)

    try {
      const result: any = await runSsh(args, {
        timeoutMs: this._controlSocketTimeoutMs,
        spawnFn: this._spawnFn,
        command: this.sshBinary
      })

      if (!sshCloseOk(result)) {
        throw this._fail(result)
      }

      forgetMaster(this.controlPath)
      this._logLine('control master closed')
    } catch (error: any) {
      // A master that refuses -O exit is the wedge that poisons re-attach, and a
      // wedged channel keeps ControlPersist from ever reaping it: stop it (#181631).
      this._logLine(`close failed; removing control socket: ${error.message}`)
      await this._stopStuckMaster()

      try {
        fs.unlinkSync(this.controlPath)
      } catch {
        void 0
      }
    }
  }
}

// Free local port for the tunnel's local end. Bind 127.0.0.1:0, read the
// kernel-assigned port, release. The benign TOCTOU window (release → forward
// grabs it) is caught upstream and retried with a fresh port.

function pickLocalPort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.unref()
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address() as net.AddressInfo
      server.close(() => resolve(port))
    })
  })
}

function createSshProbeConnection(config, options: any = {}) {
  return new SshConnection(config, { ...options, mux: false })
}

// Bootstrap loops poll a remote for readiness; a newer attempt aborts the
// signal so the stale one stops polling and unwinds. `superseded` tells the
// caller this was replaced, not that it failed.
function assertBootstrapNotSuperseded(signal) {
  if (signal?.aborted) {
    const error: any = new Error('SSH bootstrap was cancelled.')
    error.kind = 'superseded'
    throw error
  }
}

export {
  assertBootstrapNotSuperseded,
  baseSshOptions,
  buildControlArgs,
  buildExecArgs,
  buildInteractiveSshArgs,
  buildMasterArgs,
  classifySshError,
  CONTROL_FORWARD_KEEPALIVE_MS,
  CONTROL_PERSIST_SECONDS,
  controlSocketPath,
  createSshProbeConnection,
  DEFAULT_CONNECT_TIMEOUT_MS,
  DEFAULT_EXEC_TIMEOUT_MS,
  DEFAULT_FORWARD_TIMEOUT_MS,
  DEFAULT_MUX_VERIFY_TIMEOUT_MS,
  EXEC_OUT_BEGIN,
  forwardSpec,
  hostArgs,
  pickLocalPort,
  posixExecCommand,
  redactSecrets,
  REMOTE_PROBE_TIMEOUT_SECS,
  resolveSshBudgetMs,
  runSsh,
  SSH_ERROR,
  SshConnection,
  sshErrorMessage,
  stopTunnelChild,
  target,
  unframeExecOutput,
  validateKeyPath,
  validateSshTarget,
  withRemoteTimeout
}
