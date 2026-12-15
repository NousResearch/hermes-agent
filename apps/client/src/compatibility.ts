/** Which Hermes gateways this client version works with, as data: the README's table is this list. */

/** One row of the compatibility matrix. */
export interface CompatibilityRow {
  /** Client versions the row covers (a semver range). */
  client: string
  /** The oldest Hermes release that serves everything `requires` names. */
  minimumHermes: string
  /** The wire the client speaks. */
  protocol: 'hermes-gateway-v1'
  /** `runtime.describe` capabilities the client cannot work without. */
  requires: readonly string[]
  /** Capabilities used when the gateway offers them; an older gateway still works without them. */
  optional: readonly string[]
}

export const COMPATIBILITY: readonly CompatibilityRow[] = [
  {
    client: '0.1.x',
    minimumHermes: 'v0.23.1',
    protocol: 'hermes-gateway-v1',
    // Turns are durable admissions (prompt.receipt, prompt.cancel by admission id); a reconnect
    // re-subscribes through the event replay.
    requires: ['durable-admission-v1', 'event-replay-v1'],
    optional: ['client-identity-v1']
  }
]

/** This client's own row. */
export const SUPPORTED = COMPATIBILITY[0]!

/** Why a gateway cannot serve this client, or undefined when it can. `null`: the gateway has no
 *  `runtime.describe` at all. The text says what to do, not only what is missing. */
export function incompatibility(capabilities: readonly string[] | null): string | undefined {
  const update = `Update Hermes to ${SUPPORTED.minimumHermes} or later (\`hermes update\`), then reconnect.`

  if (capabilities === null) {
    return `This Hermes gateway is older than ${SUPPORTED.protocol} (it has no runtime.describe). ${update}`
  }

  const missing = SUPPORTED.requires.filter(name => !capabilities.includes(name))

  return missing.length
    ? `This Hermes gateway lacks ${missing.join(', ')}, which @nousresearch/hermes-client ${SUPPORTED.client} needs. ${update}`
    : undefined
}
