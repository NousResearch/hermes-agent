import { lstatSync, mkdirSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

const lexists = (path: string) => {
  try {
    lstatSync(path)

    return true
  } catch {
    return false
  }
}

/** The name of a missing named home `<root>/profiles/<name>` whose delete or rename left its record in
 *  `profiles/.deleted/<name>`, else null. A TUI left running on that home must not recreate it. This
 *  mirrors the record check of the Python guard (`hermes_constants._refuse_retired_profile_home`), but
 *  does not verify that the root is this install's and collapses `..` lexically. */
export function retiredProfileName(home: string): null | string {
  const path = resolve(home)
  const parent = dirname(path)
  const name = basename(path)

  if (basename(parent) !== 'profiles' || !name || name.startsWith('.') || lexists(path)) {
    return null
  }

  return lexists(join(parent, '.deleted', name)) ? name : null
}

/** `mkdirSync(dir, { recursive: true, mode })`, refused with ENOENT when `dir` lies in `home` and `home` is
 *  a retired profile home (see `retiredProfileName`). */
export function mkdirUnderHome(dir: string, home: string, mode?: number): void {
  const rel = relative(resolve(home), resolve(dir))
  const inside = rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel)
  const name = inside ? retiredProfileName(home) : null

  if (name) {
    throw Object.assign(
      new Error(`Profile '${name}' was deleted or renamed; create it again with \`hermes profile create ${name}\``),
      { code: 'ENOENT', path: dir }
    )
  }

  mkdirSync(dir, { mode, recursive: true })
}
