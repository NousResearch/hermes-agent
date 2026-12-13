/**
 * The one short form every surface names a version by: `<release>+<distance>`
 * (`0.21.5+1913`), matching `hermes --version` minus its commit. The commit
 * (`.g<sha>`, `.dirty`) is build metadata the expanded version details show in
 * full; in a label it only adds noise. Callers own the `v` prefix, which the
 * localized copy already carries.
 */
export function shortVersion(version: string): string {
  return version.replace(/^v/, '').replace(/(\+\d+)\.g[0-9a-f]+(?:\.dirty)?$/i, '$1')
}

/** `1213-1244` from an install stamp — the only identity a non-git build has,
 *  since it carries no sha and every rebuild of the same source looks alike. */
export function buildStampLabel(builtAt: string | null | undefined): string | null {
  if (!builtAt) {
    return null
  }

  const at = new Date(builtAt)

  if (Number.isNaN(at.getTime())) {
    return null
  }

  const pad = (value: number): string => String(value).padStart(2, '0')

  return `${pad(at.getMonth() + 1)}${pad(at.getDate())}-${pad(at.getHours())}${pad(at.getMinutes())}`
}

/** Two names for the same release (`0.22.0`, `0.22.0+19.gabc`, `0.22.0 (stable #4, abc)`)
 *  describe one build; a caller naming participants uses this to avoid repeating it. */
export function sameVersionLine(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) {
    return false
  }

  const core = /\d+\.\d+\.\d+/
  return (a.match(core)?.[0] ?? shortVersion(a)) === (b.match(core)?.[0] ?? shortVersion(b))
}
