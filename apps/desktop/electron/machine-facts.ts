// What a saved SSH machine is (`facts`, measured over SSH by the Python side) and what the user says it is
// for (`description`). The Desktop only has to carry both through its own writes of the shared registry:
// the TypeScript twin of the normalizers in hermes_cli/machine_facts.py. Change one, change both.

export interface MachineFacts {
  os?: string
  arch?: string
  hostname?: string
  username?: string
  home?: string
  cpu?: string
  cores?: number
  memory_gb?: number
  gpus?: string[]
}

const DESCRIPTION_MAX = 200
const TEXT_MAX = 128
const GPUS_MAX = 16
const TEXT_FIELDS = ['os', 'arch', 'hostname', 'username', 'home', 'cpu'] as const
const COUNT_FIELDS = ['cores', 'memory_gb'] as const

function cleanText(value: unknown, limit = TEXT_MAX): string {
  if (typeof value !== 'string') {
    return ''
  }

  // eslint-disable-next-line no-control-regex
  const line = value.replace(/[\s\x00-\x1f\x7f]+/g, ' ').trim()

  return Array.from(line).slice(0, limit).join('').trim()
}

export const normalizeDescription = (value: unknown): string => cleanText(value, DESCRIPTION_MAX)

export function normalizeFacts(raw: unknown): MachineFacts | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return undefined
  }

  const source = raw as Record<string, unknown>
  const facts: MachineFacts = {}

  for (const field of TEXT_FIELDS) {
    const text = cleanText(source[field])

    if (text) {
      facts[field] = text
    }
  }

  for (const field of COUNT_FIELDS) {
    const count = source[field]

    if (typeof count === 'number' && Number.isInteger(count) && count > 0 && count < 2 ** 31) {
      facts[field] = count
    }
  }

  const gpus = Array.isArray(source.gpus)
    ? source.gpus
        .slice(0, GPUS_MAX)
        .map(gpu => cleanText(gpu))
        .filter(Boolean)
    : []

  if (gpus.length) {
    facts.gpus = gpus
  }

  return Object.keys(facts).length ? facts : undefined
}

/** The registry fields an ssh row stores beside its dial fields. */
export function machineAbout(entry: { description?: unknown; facts?: unknown }): {
  description?: string
  facts?: MachineFacts
} {
  const description = normalizeDescription(entry.description)
  const facts = normalizeFacts(entry.facts)

  return { ...(description ? { description } : {}), ...(facts ? { facts } : {}) }
}

type SshHost = { host?: string; port?: number; user?: string }

export const sameSshHost = (a: SshHost, b: SshHost): boolean =>
  a.host === b.host && a.user === b.user && a.port === b.port
