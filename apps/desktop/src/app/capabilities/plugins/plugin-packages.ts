import type { PluginRecord } from '@/contrib/plugins-store'
import type { AgentPluginRow } from '@/store/agent-plugins'

/**
 * One row per PACKAGE on the Plugins page. A package may have a desktop half
 * (loaded into this app, same for every profile), an agent half (installed in
 * the SELECTED profile's backend), or both — a unified package whose folder
 * ships `plugin.yaml` next to `desktop/plugin.js`.
 *
 * The join key is the package folder name: the agent row's `name` and the
 * desktop record's `packageName` (stamped by Electron when it copies the half
 * out to the app root). A standalone desktop plugin or an agent-only package
 * simply has one side empty.
 */
export type PackageKind = 'agent' | 'both' | 'desktop'

export interface PluginPackage {
  key: string
  name: string
  description: string
  kind: PackageKind
  desktop: null | PluginRecord
  agent: AgentPluginRow | null
  /** Agent half exists on disk somewhere (its desktop half is here) but is not
   *  installed in the selected profile — the "Install here" affordance. */
  agentMissingInProfile: boolean
  /** Desktop half is declared by the agent package but the app has no copy yet
   *  (Electron's reconcile has not run, or the copy failed). */
  desktopMissing: boolean
}

/** Folder name when a desktop record lives in the UNIFIED agent-plugins root
 *  (`~/.hermes/plugins/<name>/desktop/plugin.js`) — legacy records from before
 *  halves were copied to the app root. */
function legacyPackageName(file?: string): null | string {
  if (!file) {
    return null
  }

  const match = /[\\/]plugins[\\/]([^\\/]+)[\\/]desktop[\\/]plugin\.js$/.exec(file)

  return match ? match[1] : null
}

export function desktopPackageName(record: PluginRecord): null | string {
  return record.packageName ?? legacyPackageName(record.file)
}

const KIND_RANK: Record<PackageKind, number> = { both: 0, agent: 1, desktop: 2 }
const DESKTOP_KIND_RANK: Record<PluginRecord['kind'], number> = { disk: 0, runtime: 1, bundled: 2 }

/** The package folder an agent row lives in: the join key Electron stamps as
 *  `packageName` (it names the desktop half after the top-level
 *  `plugins/<folder>/`, and a hand-copied folder need not match its manifest
 *  name). Nested rows (`image_gen/foo`) keep their unique canonical key; the
 *  manifest name is the fallback for backends that report no `install_dir`. */
export function agentPackageName(row: AgentPluginRow): string {
  if (row.key?.includes('/')) {
    return row.key
  }

  return row.install_dir?.split(/[\\/]/).filter(Boolean).pop() ?? row.name
}

export function mergePluginPackages(
  desktopRecords: readonly PluginRecord[],
  agentRows: readonly AgentPluginRow[]
): PluginPackage[] {
  const byKey = new Map<string, PluginPackage>()

  for (const row of agentRows) {
    const key = agentPackageName(row)
    byKey.set(key, {
      key,
      name: row.name,
      description: row.description,
      kind: row.has_desktop_half ? 'both' : 'agent',
      desktop: null,
      agent: row,
      agentMissingInProfile: false,
      desktopMissing: Boolean(row.has_desktop_half)
    })
  }

  for (const record of desktopRecords) {
    const pkg = desktopPackageName(record)

    if (pkg) {
      const existing = byKey.get(pkg)

      if (existing) {
        existing.desktop = record
        existing.kind = 'both'
        existing.desktopMissing = false
        // The desktop half carries the human display name ("Pixel Overlay"
        // vs the folder-shaped agent name); keep the title stable whichever
        // profile is selected.
        existing.name = record.name
        existing.description ||= record.description ?? ''

        continue
      }

      // Desktop half present, agent half absent from THIS profile.
      byKey.set(pkg, {
        key: pkg,
        name: record.name,
        description: record.description ?? '',
        kind: 'both',
        desktop: record,
        agent: null,
        agentMissingInProfile: true,
        desktopMissing: false
      })

      continue
    }

    byKey.set(`desktop:${record.id}`, {
      key: `desktop:${record.id}`,
      name: record.name,
      description: record.description ?? '',
      kind: 'desktop',
      desktop: record,
      agent: null,
      agentMissingInProfile: false,
      desktopMissing: false
    })
  }

  return [...byKey.values()].sort((a, b) => {
    const rank = KIND_RANK[a.kind] - KIND_RANK[b.kind]

    if (rank !== 0) {
      return rank
    }

    if (a.desktop && b.desktop) {
      const dk = DESKTOP_KIND_RANK[a.desktop.kind] - DESKTOP_KIND_RANK[b.desktop.kind]

      if (dk !== 0) {
        return dk
      }
    }

    return a.name.localeCompare(b.name)
  })
}

/** What this machine's copy of a package's Desktop half is, measured against the agent row. */
export type DesktopHalfState = 'missing' | 'stale'

export interface DesktopHalfPlan {
  key: string
  name: string
  /** What Electron's installer takes: a repo, or the repo plus the package root it sits in. */
  identifier: string
  /** The exact commit the agent half is installed at. */
  sha: string
  state: DesktopHalfState
  /** Stale repair is conditional on this existing local copy. */
  previousSha?: string
}

/** The commit the backend reports for this package's installed tree. */
function installedRevision(row: AgentPluginRow): string | undefined {
  const sha = row.installed_sha

  return sha && /^[0-9a-f]{40}$/i.test(sha) ? sha.toLowerCase() : undefined
}

/** `owner/repo` (or a URL) plus an optional package root -> the identifier
 *  `resolvePluginGitUrl` reads back into (gitUrl, subdir). A bare `#subdir` on a GitHub URL is
 *  dropped by that resolver's GitHub arm, so a GitHub subdir rides the `/tree/HEAD/<dir>` form. */
export function desktopHalfIdentifier(repo: string, subdir?: null | string): null | string {
  const trimmed = repo.trim()

  if (!trimmed) {
    return null
  }

  const dir = (subdir ?? '').trim().replace(/^\/+|\/+$/g, '')
  const github = /^https:\/\/github\.com\/([^/\s]+)\/([^/\s#]+?)(?:\.git)?$/.exec(trimmed)

  const short =
    !trimmed.includes(':') && !trimmed.includes('://') ? /^([^/\s]+)\/([^/\s#]+?)(?:\.git)?$/.exec(trimmed) : null

  const ownerRepo = github ? `${github[1]}/${github[2]}` : short ? `${short[1]}/${short[2]}` : null

  if (ownerRepo) {
    return dir ? `https://github.com/${ownerRepo}/tree/HEAD/${dir}` : `https://github.com/${ownerRepo}.git`
  }

  return dir ? `${trimmed}#${dir}` : trimmed
}

/** The repair this machine needs for a package's Desktop half, or null when it has it (or the row
 *  cannot prove which tree to install). Missing = no copy here; stale = the copy records a
 *  different commit than the backend has installed. A half with no recorded origin is never
 *  planned: hand-installed folders are the user's. */
export function desktopHalfPlan(pkg: PluginPackage): null | DesktopHalfPlan {
  const { agent, desktop } = pkg

  if (!agent?.has_desktop_half) {
    return null
  }

  const sha = installedRevision(agent)
  // Prefer the upstream row's installer-owned source, including the package root.
  // An app-only marker cannot establish the selected backend's source.
  const [repo, subdir, ...extra] = (agent.installed_source ?? '').split('#')

  if (!sha || !repo || extra.length) {
    return null
  }

  const identifier = desktopHalfIdentifier(repo, subdir)

  if (!identifier) {
    return null
  }

  if (!desktop) {
    return pkg.desktopMissing ? { identifier, key: pkg.key, name: pkg.name, sha, state: 'missing' } : null
  }

  const local = desktop.packageOrigin?.sha

  return local && /^[0-9a-f]{40}$/i.test(local) && local.toLowerCase() !== sha
    ? { identifier, key: pkg.key, name: pkg.name, previousSha: local.toLowerCase(), sha, state: 'stale' }
    : null
}
