/**
 * Keep the renderer's compiled script between launches.
 *
 * Chromium stores V8's compiled code on disk for http(s) pages only, so a packaged window,
 * which loads over `file:`, used to compile the whole bundle again on every launch. Marking
 * `file` as a code-cache scheme turns the store on without moving the page to a new origin,
 * so everything the renderer saved under `file://` stays where it is. Entries are matched by
 * a hash of the script's source, so a changed file is compiled afresh.
 */
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'

import type { CustomScheme, Session } from 'electron'

/** Every scheme the app registers. Electron takes one list, once, before `ready`. */
export function privilegedSchemes(mediaScheme: string): CustomScheme[] {
  return [
    { scheme: mediaScheme, privileges: { secure: true, standard: true, stream: true, supportFetchAPI: true } },
    // Electron refuses `codeCache` without `standard`. Chromium already treats `file` as
    // standard, and web pages still cannot open or read local files.
    { scheme: 'file', privileges: { codeCache: true, standard: true } }
  ]
}

/**
 * Empty the store once per renderer build. An update renames every chunk, so the old entries
 * can never be used again and would pile up to Chromium's size limit (hundreds of MB).
 */
export async function dropOldScriptCache(
  session: Pick<Session, 'clearCodeCaches'>,
  userData: string,
  rendererIndex: string
): Promise<void> {
  const stampFile = path.join(userData, 'script-cache-build')

  const build = createHash('sha256')
    .update(await readFile(rendererIndex))
    .digest('hex')

  if ((await readFile(stampFile, 'utf8').catch(() => '')) === build) {
    return
  }

  await session.clearCodeCaches({})
  await writeFile(stampFile, build)
}
