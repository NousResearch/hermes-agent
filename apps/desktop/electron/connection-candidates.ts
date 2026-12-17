/**
 * Which saved connection the app should dial, and what it should tell the user about it.
 *
 * Two problems this solves (both reported from the Windows build):
 *
 *  - The window dialed `registry.primary` and nothing else. When that one target went
 *    stale — an uninstall/reinstall keeps the store file, so the new build inherited the
 *    old dead address — the app sat on "connecting" forever with no way to see that a
 *    second, working connection was right there in the same file.
 *  - A failure showed one generic line. Supporting it meant guessing which hop broke:
 *    DNS, TCP, HTTP, the ws-ticket mint, or the socket that followed.
 *
 * Everything here is pure: the caller supplies the probe and the clock, so the ordering,
 * the fallback rule and the wording are all testable without electron or a network.
 */

/** Where a candidate address came from. `primary` is the registry owner; the rest are fallbacks. */
export type CandidateSource = 'bundled-default' | 'last-used' | 'primary'

export interface ConnectionCandidate {
  label: string
  source: CandidateSource
  url: string
}

/** One probe attempt, as the caller's prober reports it. */
export interface ProbeOutcome {
  /** Short, human-readable state: `200 +61ms`, `TCP unreachable`, `timeout 8000ms`. */
  detail: string
  ok: boolean
}

export interface CandidateAttempt {
  candidate: ConnectionCandidate
  elapsedMs: number
  outcome: ProbeOutcome
}

export interface CandidateResolution {
  attempts: CandidateAttempt[]
  /** The first candidate whose probe succeeded; null when every one failed. */
  winner: ConnectionCandidate | null
}

const LABELS: Record<CandidateSource, string> = {
  primary: '主连接',
  'last-used': '上次使用',
  'bundled-default': '安装包预置'
}

/**
 * The dial order: the registry's primary, then the connection it last used, then the one
 * the installer shipped. Duplicates are dropped by URL — the same gateway listed twice
 * only costs another timeout.
 */
export function buildCandidateChain(
  primary: ConnectionCandidate | null | undefined,
  lastUsed: ConnectionCandidate | null | undefined,
  bundled: ConnectionCandidate | null | undefined
): ConnectionCandidate[] {
  const chain: ConnectionCandidate[] = []
  const seen = new Set<string>()

  for (const candidate of [primary, lastUsed, bundled]) {
    const url = candidate?.url?.trim()

    if (!candidate || !url) {
      continue
    }

    // `https://gw:443/` and `https://gw` are the same target; probing both just burns a timeout.
    const key = normalizedCandidateKey(url)

    if (seen.has(key)) {
      continue
    }

    seen.add(key)
    chain.push(candidate)
  }

  return chain
}

/** Dedupe key: host lowercased, default port and trailing slash dropped, path case kept. */
function normalizedCandidateKey(url: string): string {
  try {
    const parsed = new URL(url)
    const path = parsed.pathname.replace(/\/+$/, '')

    return `${parsed.protocol}//${parsed.host}${path}${parsed.search}`
  } catch {
    return url.toLowerCase()
  }
}

/** Label for a source, for the connection page's "来源" row. */
export function candidateSourceLabel(source: CandidateSource): string {
  return LABELS[source]
}

/**
 * Probe candidates in order and stop at the first success. A fallback is reported, never
 * silent: `attempts` carries every try so the UI can say "已回退到上次使用" and still show
 * why the primary failed.
 */
export async function resolveCandidateChain(
  chain: ConnectionCandidate[],
  probe: (candidate: ConnectionCandidate) => Promise<ProbeOutcome>,
  now: () => number = () => Date.now()
): Promise<CandidateResolution> {
  const attempts: CandidateAttempt[] = []

  for (const candidate of chain) {
    const startedAt = now()

    let outcome: ProbeOutcome

    try {
      outcome = await probe(candidate)
    } catch (error) {
      // A probe that throws is a failed candidate, not a failed decision.
      outcome = { ok: false, detail: error instanceof Error ? error.message : String(error) }
    }

    attempts.push({ candidate, elapsedMs: now() - startedAt, outcome })

    if (outcome.ok) {
      return { attempts, winner: candidate }
    }
  }

  return { attempts, winner: null }
}

export type LinkKind = 'lan' | 'local' | 'mesh' | 'public'

const MESH_PREFIXES = ['100.64.']

function isPrivateIPv4(host: string): boolean {
  const parts = host.split('.').map(Number)

  if (parts.length !== 4 || parts.some(part => !Number.isInteger(part) || part < 0 || part > 255)) {
    return false
  }

  const [a, b] = parts

  return a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
}

/**
 * Which path an address implies. The mesh range is checked before "private" because
 * a mesh address (100.64.0.0/10, RFC 6598) is both private-looking — and "局域网" for a mesh
 * address would send support looking at the wrong network. Anything not private is treated as
 * public.
 */
export function classifyLink(url: string): LinkKind {
  let host: string

  try {
    host = new URL(url).hostname.toLowerCase()
  } catch {
    return 'public'
  }

  if (host === 'localhost' || (host === '127.0.0.1' || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host)) || host === '::1' || host === '[::1]') {
    return 'local'
  }

  if (MESH_PREFIXES.some(prefix => host.startsWith(prefix))) {
    return 'mesh'
  }

  return isPrivateIPv4(host) ? 'lan' : 'public'
}

const LINK_LABELS: Record<LinkKind, string> = {
  local: '本机',
  lan: '局域网',
  mesh: '组网隧道',
  public: '公网'
}

export function linkKindLabel(kind: LinkKind): string {
  return LINK_LABELS[kind]
}

export interface DiagnosticsInput {
  build?: string
  configPath?: string
  resolution: CandidateResolution
  wsClose?: { code?: number; reason?: string }
  wsTicket?: { detail: string; status?: number }
}

/**
 * The "copy diagnostics" block. Fixed key: value lines on purpose — it is pasted into a
 * chat, so it must stay readable as text and must never include credentials (the URL is
 * printed as host + path only, which also drops any user:pass a hand-edited config kept).
 */
export function buildDiagnosticsText(input: DiagnosticsInput): string {
  const lines: string[] = []
  const push = (key: string, value: string) => lines.push(`${key}: ${value}`)

  if (input.build) {
    push('版本', input.build)
  }

  const winner = input.resolution.winner

  if (winner) {
    // Value match, not reference: this input may have crossed an IPC boundary (or been rebuilt
    // from state), after which `attempt.candidate` is a different object with the same fields.
    const win = input.resolution.attempts.find(
      attempt =>
        attempt.candidate === winner ||
        (attempt.candidate.source === winner.source && attempt.candidate.url === winner.url)
    )
    push('目标', describeUrl(winner.url))
    push('链路', linkKindLabel(classifyLink(winner.url)))
    push('来源', candidateSourceLabel(winner.source))
    push('探活', win ? `${win.outcome.detail} (${win.elapsedMs}ms)` : 'ok')
  } else {
    push('目标', '未连上任何连接')
  }

  if (input.configPath) {
    push('配置文件', input.configPath)
  }

  if (input.wsTicket) {
    const status = input.wsTicket.status !== undefined ? ` (HTTP ${input.wsTicket.status})` : ''
    push('ws-ticket', `${input.wsTicket.detail}${status}`)
  }

  if (input.wsClose) {
    const parts = [input.wsClose.code !== undefined ? `code ${input.wsClose.code}` : 'no code']
    if (input.wsClose.reason) {
      parts.push(input.wsClose.reason)
    }
    push('WS 关闭', parts.join(' · '))
  }

  if (input.resolution.attempts.length > 0) {
    lines.push('候选:')
    for (const attempt of input.resolution.attempts) {
      const mark = attempt.outcome.ok ? 'OK  ' : 'FAIL'
      lines.push(
        `  ${mark} ${candidateSourceLabel(attempt.candidate.source)} ${describeUrl(attempt.candidate.url)} — ${attempt.outcome.detail} (${attempt.elapsedMs}ms)`
      )
    }
  }

  return lines.join('\n')
}

/** `host[:port][/path]` only: never the scheme's userinfo, never a query or fragment. */
export function describeUrl(url: string): string {
  try {
    const parsed = new URL(url)
    const path = parsed.pathname.replace(/\/+$/, '')

    return `${parsed.host}${path}`
  } catch {
    // An unparsable URL is exactly the hand-edited case that keeps `user:pass@host` in the
    // string, and this text gets pasted into a chat — never echo it back raw.
    const head = url.split(/[?#]/)[0]
    const authority = head.includes('://') ? head.split('://')[1] : head
    const host = (authority.includes('@') ? authority.split('@').pop() || '' : authority).replace(/\/+$/, '')

    return host || '<invalid-url>'
  }
}
