import fsp from 'node:fs/promises'
import type { IncomingMessage } from 'node:http'
import https from 'node:https'
import os from 'node:os'
import path from 'node:path'

import { unzipSync } from 'fflate'

export const COMMIT_SHA = /^[0-9a-f]{40}(?:[0-9a-f]{24})?$/

const SAFE_SEGMENT = /^(?!\.{1,2}$)[A-Za-z0-9._-]+$/
// Nothing that leaves the folder or that Windows reads as a drive, stream or separator.
// eslint-disable-next-line no-control-regex -- control characters are what this refuses
const UNSAFE_SEGMENT = /^\.{0,2}$|[\\:\u0000-\u001f]/
const MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
const MAX_PLUGIN_BYTES = 64 * 1024 * 1024
const MAX_PLUGIN_FILES = 5_000
const DOWNLOAD_TIMEOUT_MS = 120_000

/** `invalid` refuses the plugin. The other kinds only say this computer could not read it, so a
 *  connected gateway may still be able to. */
export type PluginArchiveErrorKind = 'invalid' | 'not-found' | 'unavailable'

export class PluginArchiveError extends Error {
  readonly kind: PluginArchiveErrorKind

  constructor(kind: PluginArchiveErrorKind, message: string) {
    super(message)
    this.kind = kind
  }
}

/** The zip a host builds for one commit of a public repository, or null when it has none we know. */
export function resolvePluginArchiveUrl(gitUrl: string, sha: string): string | null {
  if (!COMMIT_SHA.test(sha) || !URL.canParse(gitUrl)) {
    return null
  }

  const { hash, host, password, pathname, protocol, search, username } = new URL(gitUrl)
  const segments = pathname.replace(/\.git$/, '').split('/').filter(Boolean)

  if (protocol !== 'https:' || username || password || search || hash || !segments.every(s => SAFE_SEGMENT.test(s))) {
    return null
  }

  if (host === 'github.com' && segments.length === 2) {
    return `https://codeload.github.com/${segments.join('/')}/zip/${sha}`
  }

  if (host === 'gitlab.com' && segments.length >= 2) {
    return `https://gitlab.com/${segments.join('/')}/-/archive/${sha}/${segments.at(-1)}-${sha}.zip`
  }

  return null
}

/** Not `fetch`: it marks every request `sec-fetch-mode: cors`, which GitLab answers with 406 unless its
 *  CDN already holds the file. Redirects are not followed. */
async function download(url: string): Promise<Buffer> {
  let response: IncomingMessage | undefined

  try {
    response = await new Promise<IncomingMessage>((resolve, reject) => {
      https.get(url, { signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS) }, resolve).on('error', reject)
    })

    const status = response.statusCode

    if (status === 404 || status === 410) {
      throw new PluginArchiveError('not-found', `The plugin's source was not found (HTTP ${status}).`)
    }

    if (status !== 200) {
      throw new PluginArchiveError('unavailable', `Could not download the plugin (HTTP ${status}).`)
    }

    const chunks: Uint8Array[] = []
    let size = 0

    for await (const chunk of response as AsyncIterable<Uint8Array>) {
      size += chunk.byteLength

      if (size > MAX_DOWNLOAD_BYTES) {
        throw new PluginArchiveError('unavailable', "The plugin's repository is too large to download without Git.")
      }

      chunks.push(chunk)
    }

    return Buffer.concat(chunks)
  } catch (err) {
    if (err instanceof PluginArchiveError) {
      throw err
    }

    throw new PluginArchiveError(
      'unavailable',
      `Could not download the plugin: ${err instanceof Error ? err.message : String(err)}`
    )
  } finally {
    response?.destroy()
  }
}

/** The files under `subdir`, keyed by their path in the repository. Links arrive as plain files
 *  holding their target, the same as a Windows checkout, so nothing here can point outside. */
function readPluginFiles(zip: Buffer, sha: string, subdir: string | null): Map<string, Uint8Array> {
  // `git archive` stores the commit as the zip comment, the last bytes of the file.
  if (zip.subarray(-sha.length).toString('latin1') !== sha) {
    throw new PluginArchiveError('invalid', 'The downloaded plugin is not the commit that was requested.')
  }

  const prefix = subdir ? `${subdir}/` : ''
  const inRepo = (name: string) => name.slice(name.indexOf('/') + 1)
  let bytes = 0
  let files = 0

  const wanted = unzipSync(zip, {
    filter: ({ name, originalSize }) => {
      const rel = inRepo(name)

      if (!rel || rel.endsWith('/') || !rel.startsWith(prefix)) {
        return false
      }

      if (rel.split('/').some(segment => UNSAFE_SEGMENT.test(segment))) {
        throw new PluginArchiveError('invalid', `The plugin contains an unsafe path (${rel}).`)
      }

      bytes += originalSize
      files += 1

      if (bytes > MAX_PLUGIN_BYTES || files > MAX_PLUGIN_FILES) {
        throw new PluginArchiveError('unavailable', 'The plugin is too large to install without Git.')
      }

      return true
    }
  })

  return new Map(Object.entries(wanted).map(([name, data]) => [inRepo(name), data]))
}

/** Download one commit and write the plugin's files to a new temporary folder, laid out like a clone. */
export async function downloadArchiveToTemp(url: string, sha: string, subdir: string | null): Promise<string> {
  const files = readPluginFiles(await download(url), sha, subdir)
  let root = ''

  try {
    root = await fsp.mkdtemp(path.join(os.tmpdir(), 'hermes-plugin-'))

    for (const [rel, data] of files) {
      const target = path.join(root, rel)
      await fsp.mkdir(path.dirname(target), { recursive: true })
      // `wx`: two names that differ only in case are one file on Windows and macOS.
      await fsp.writeFile(target, data, { flag: 'wx' })
    }

    return root
  } catch (err) {
    if (root) {
      await fsp.rm(root, { recursive: true, force: true }).catch(() => undefined)
    }

    throw new PluginArchiveError(
      'unavailable',
      `Could not unpack the plugin on this computer: ${err instanceof Error ? err.message : String(err)}`
    )
  }
}
