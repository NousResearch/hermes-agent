/** Profile-aware attach: `hermes [-p <profile>] gateway attach --json`, the grant every local client
 *  uses (a WebSocket URL plus a single-use ticket), run again for every reconnect. */
import { execFile } from 'node:child_process'

import { SUPPORTED } from './compatibility.js'
import { AttachError, IncompatibleGatewayError, ProfileMismatchError } from './errors.js'

/** One attach grant (`hermes gateway attach --json`). */
export interface Grant { url: string; protocols: string[]; profile_id: string; instance_id: string }

export interface AttachOptions {
  /** The `hermes` executable (default: `hermes` on PATH). */
  command?: string
  /** Profile name (`hermes -p <profile>`); omitted: the CLI's active profile. */
  profile?: string
  /** Environment for the `hermes` child (default: this process's). */
  env?: Record<string, string | undefined>
  /** Seconds `gateway attach` may spend starting the gateway (its `--timeout`). */
  timeoutSeconds?: number
}

interface AttachReply {
  url?: string
  protocols?: string[]
  message?: string
  endpoint?: { profile_id?: string; instance_id?: string }
}

/** A CLI that predates `gateway attach` (Hermes's own parser, or argparse's default wording). */
const NO_ATTACH = /'attach' is not a `?hermes gateway`? command|invalid choice: '?attach'?/

/** One `gateway attach` run. `start` ensures the gateway, `recover` re-ensures one that is not ready. */
export function attach(options: AttachOptions, start: boolean, recover: boolean): Promise<Grant> {
  const command = options.command ?? 'hermes'
  const args = [...(options.profile ? ['-p', options.profile] : []), 'gateway', 'attach', '--json',
    ...(options.timeoutSeconds ? ['--timeout', String(options.timeoutSeconds)] : []),
    ...(start ? ['--start'] : recover ? ['--recover'] : [])]

  return new Promise((resolve, reject) => {
    execFile(command, args, { encoding: 'utf8', env: options.env ?? process.env, maxBuffer: 1 << 20 }, (error, stdout, stderr) => {
      if ((error as NodeJS.ErrnoException | null)?.code === 'ENOENT') {
        return reject(new AttachError(`\`${command}\` was not found. Install Hermes, or pass its path as \`hermesCommand\`.`))
      }

      if (NO_ATTACH.test(stderr)) {
        return reject(new IncompatibleGatewayError(
          `\`${command}\` has no \`gateway attach\`: this Hermes is older than ${SUPPORTED.minimumHermes}. ` +
          'Update Hermes (`hermes update`), then reconnect.'))
      }

      let reply: AttachReply

      try {
        reply = JSON.parse(stdout.trim().split('\n').pop() ?? '') as AttachReply
      } catch {
        return reject(new AttachError(`\`${command} gateway attach\` failed: ${(stderr || stdout).trim().slice(-400) || String(error)}`))
      }

      if (!reply.url || !reply.protocols || !reply.endpoint?.profile_id) {
        return reject(new AttachError(reply.message || `\`${command} gateway attach\` returned no connection.`))
      }

      resolve({ url: reply.url, protocols: reply.protocols, profile_id: reply.endpoint.profile_id,
        instance_id: reply.endpoint.instance_id ?? '' })
    })
  })
}

/** The default `attach` of a `HermesClient`, for callers that wrap it (a tunnel, a proxy): runs
 *  `hermes [-p <profile>] gateway attach --json` per dial and pins the first grant's profile, so a
 *  reconnect that lands on another profile is refused, never used. One per client. */
export function hermesAttach(options: AttachOptions = {}): (start: boolean, recover: boolean) => Promise<Grant> {
  let pinned: string | undefined

  return async (start, recover) => {
    const grant = await attach(options, start, recover)

    // A profile is identified by its home: a named one's is `<root>/profiles/<name>`.
    if (options.profile && options.profile !== 'default' && grant.profile_id.split(/[\\/]/).slice(-2).join('/') !== `profiles/${options.profile}`) {
      throw new ProfileMismatchError(`Asked for profile ${options.profile}, but the gateway handed out ${grant.profile_id}. ` +
        'Check `hermes profile list` and the profile name.')
    }

    pinned ??= grant.profile_id

    if (grant.profile_id !== pinned) {
      throw new ProfileMismatchError(`The gateway now serves profile ${grant.profile_id}, not ${pinned}, which this ` +
        'client attached to. Its threads belong to that profile: create a new client for the other one.')
    }

    return grant
  }
}
