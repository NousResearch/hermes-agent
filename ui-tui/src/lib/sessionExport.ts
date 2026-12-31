import { statSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path'

import { mkdirUnderHome } from './profileHome.js'

export interface SessionExportPayload {
  content: string
  filename?: string
  format: string
}

const pad = (n: number) => String(n).padStart(2, '0')

/** `hermes_conversation_YYYYMMDD_HHMMSS.<fmt>`: the classic CLI's /save default name. */
export const defaultSaveName = (format: string, now = new Date()) =>
  `hermes_conversation_${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_` +
  `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}.${format}`

/** Create `path`, or the first free `<stem>-N<ext>` beside it (the classic CLI's write_new_file).
 *  `wx` makes the check and the create one step, so another process cannot take the name in between. */
function writeNewFile(path: string, content: string): string {
  const ext = extname(path)
  const stem = path.slice(0, path.length - ext.length)

  for (let n = 1; ; n++) {
    const candidate = n === 1 ? path : `${stem}-${n}${ext}`

    try {
      writeFileSync(candidate, content, { encoding: 'utf8', flag: 'wx' })

      return candidate
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') {
        throw error
      }

      // A folder (an error), pipe or device holds nothing to keep: open the name as typed.
      if (statSync(path, { throwIfNoEntry: false })?.isFile() === false) {
        writeFileSync(path, content, 'utf8')

        return path
      }
    }
  }
}

/** Write a `session.export` payload on THIS machine (the client), never the gateway host: a named
 *  file resolves against `cwd` (the user's launch folder: the launcher starts Node inside the
 *  install), else `<HERMES_HOME>/sessions/saved/<the owner's filename>`. An existing file is kept
 *  and the export lands beside it as `<stem>-N` unless `overwrite`. Returns the written path, plus
 *  `kept` (the existing file's name) when it was renamed around one. */
export function writeSessionExport(
  payload: SessionExportPayload,
  filename?: string,
  cwd = process.cwd(),
  overwrite = false
): { kept?: string; path: string } {
  const home = process.env.HERMES_HOME ?? join(homedir(), '.hermes')

  const requested = filename
    ? isAbsolute(filename.replace(/^~(?=$|\/)/, homedir()))
      ? filename.replace(/^~(?=$|\/)/, homedir())
      : resolve(cwd, filename)
    : join(home, 'sessions', 'saved', basename(payload.filename || defaultSaveName(payload.format)))

  mkdirUnderHome(dirname(requested), home)

  if (overwrite) {
    writeFileSync(requested, payload.content, 'utf8')

    return { path: requested }
  }

  const path = writeNewFile(requested, payload.content)

  return path === requested ? { path } : { kept: basename(requested), path }
}
