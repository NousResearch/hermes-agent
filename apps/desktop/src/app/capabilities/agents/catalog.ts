import { PROFILE_ID_ARG_RE } from '@hermes/shared/profile-id'
import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'

import type { AgentCatalogRow, CatalogProfile } from '@/api/profiles'
import { slugifyProfileName } from '@/plugins/hermes-bots/labels'

import {
  CATALOG_BASE,
  type CatalogEntry,
  catalogImageUrl,
  catalogLabel,
  fetchCatalogJson,
  searchText
} from '../catalog/catalog-data'

import { manifestVersion, newerFormat } from './gateway-support'

/** The catalog slug stays in id; name is the display title used by Market cards. */
export interface AgentRecipe extends CatalogEntry {
  tier: AgentCatalogRow['tier']
  starters: NonNullable<AgentCatalogRow['starters']>
  instructions: string
  job: string
  notMyJob: string
  connectors: NonNullable<AgentCatalogRow['connectors']>
  plugins: NonNullable<AgentCatalogRow['plugins']>
  skills: NonNullable<AgentCatalogRow['skills']>
  mcpServers: NonNullable<AgentCatalogRow['mcpServers']>
  envRequires: NonNullable<AgentCatalogRow['envRequires']>
  playbooks: NonNullable<AgentCatalogRow['playbooks']>
  routines: NonNullable<AgentCatalogRow['routines']>
  /** Ships with Hermes: the connected machine installs its own copy, whatever the hosted feed lists. */
  bundled: boolean
  /** Removed from the catalog: only what the installed copy records is known. */
  unlisted?: boolean
  /** Listed in a format this app cannot read. Only what a card shows is kept. */
  newerFormat?: boolean
}

const avatars = import.meta.glob<string>('../../../../../../agent-catalog/bundled/*/avatar.webp', {
  eager: true,
  import: 'default',
  query: '?url'
})

function httpsUrl(value?: string) {
  const url = value && URL.parse(value)
  return url && url.protocol === 'https:' ? url.href : null
}

const text = (value: unknown) => (typeof value === 'string' ? value.trim() : '')

// The hosted feed and older backends may omit parts of the recipe. Ignore malformed
// declarations rather than letting an invalid label or description break the sheet.
function declarations<T extends { description?: string }>(rows: T[] | undefined, ...keys: (keyof T)[]): T[] {
  if (!Array.isArray(rows)) {
    return []
  }
  return rows.filter(
    row =>
      keys.every(key => text(row?.[key])) &&
      (row.description == null || typeof row.description === 'string') &&
      (!('name' in row) || typeof row.name === 'string') &&
      (!('title' in row) || typeof row.title === 'string')
  )
}

function agentRecipe(row: AgentCatalogRow): AgentRecipe {
  const { name: id, title, category, tier, description } = row
  const author = `@${row.maintainer.replace(/^@/, '')}`
  const tags = Array.isArray(row.tags) ? row.tags.filter(tag => typeof tag === 'string') : []
  const tools = row.toolsets
  const connectors = declarations(row.connectors, 'slug')
  const plugins = declarations(row.plugins, 'name').map(({ name, description, required, ref }) => ({
    name,
    description,
    required: required !== false,
    ref: text(ref)
  }))
  const skills = declarations(row.skills, 'name').map(({ name, title, description }) => ({ name, title, description }))
  const mcpServers = declarations(row.mcpServers, 'name')
  const playbooks = declarations(row.playbooks, 'name')
  const metadata = [
    category,
    tier,
    ...skills.flatMap(skill => [skill.name, skill.title]),
    author,
    ...tools,
    ...tags,
    ...connectors.flatMap(app => [app.slug, app.name]),
    ...plugins.map(plugin => plugin.name),
    ...mcpServers.map(server => server.name),
    ...playbooks.flatMap(book => [book.name, book.title])
  ]
    .filter(Boolean)
    .join(' ')
  const sourceUrl = httpsUrl(row.repo)
  const imageUrl =
    catalogImageUrl(row.image) ??
    (row.bundled === true ? avatars[`../../../../../../agent-catalog/bundled/${id}/avatar.webp`] : null)
  return {
    id,
    identifier: id,
    name: title,
    description,
    overview: '',
    category,
    categoryLabel: catalogLabel(category),
    source: tier,
    tier,
    author,
    imageUrl: imageUrl ?? null,
    tools,
    tags,
    hooks: [],
    platforms: [],
    requirements: [],
    version: text(row.version),
    requiresHermes: row.requiresHermes ?? '',
    repo: sourceUrl ?? '',
    sha: typeof row.sha === 'string' ? row.sha : '',
    subdir: row.subdir ?? '',
    stars: null,
    sourceUrl,
    docsUrl: httpsUrl(row.docsUrl),
    instructions: text(row.instructions),
    job: text(row.job),
    notMyJob: text(row.notMyJob),
    connectors,
    plugins,
    skills,
    mcpServers,
    envRequires: declarations(row.envRequires, 'name'),
    playbooks,
    routines: declarations(row.routines, 'id', 'name', 'schedule'),
    bundled: row.bundled === true,
    starters: Array.isArray(row.starters)
      ? row.starters.filter(starter => typeof starter?.label === 'string' && typeof starter.prompt === 'string')
      : [],
    featured: typeof row.featured === 'number' && row.featured > 0 ? row.featured : undefined,
    search: searchText(`${id} ${title} ${description} ${metadata}`),
    searchNames: [searchText(title), searchText(id)],
    searchMetadata: searchText(metadata)
  }
}

/** All that is read from a listing in a newer format. */
function cardOnly(row: AgentCatalogRow): AgentRecipe {
  const { name, title, description, maintainer, tier, category, version, repo, sha, subdir, bundled, tags, image } = row
  const card = { name, title, description, maintainer, tier, category, version, tags, toolsets: [] }
  return {
    ...agentRecipe({
      ...card,
      repo: text(repo),
      sha,
      subdir: text(subdir),
      bundled: bundled === true,
      image: text(image)
    }),
    newerFormat: true
  }
}

export function parseAgentCatalog(data: unknown) {
  if (!Array.isArray(data)) {
    throw new Error('Invalid agent catalog')
  }
  const entries = new Map<string, AgentRecipe>()
  for (const row of data) {
    const format = row ? manifestVersion(row) : undefined
    if (
      row &&
      format &&
      typeof row.name === 'string' &&
      row.name &&
      typeof row.title === 'string' &&
      row.title &&
      typeof row.category === 'string' &&
      typeof row.description === 'string' &&
      typeof row.maintainer === 'string' &&
      ['official', 'verified', 'community'].includes(row.tier) &&
      (newerFormat(format) ||
        (Array.isArray(row.toolsets) && row.toolsets.every((key: unknown) => typeof key === 'string')))
    ) {
      entries.set(row.name, newerFormat(format) ? cardOnly(row) : agentRecipe(row))
    }
  }
  if (data.length && !entries.size) {
    throw new Error('Invalid agent catalog')
  }
  return [...entries.values()]
}

/** A removed agent has no listing, so its card and sheet come from the installed copy. */
function recalledRecipe({ id, name, display_name, description, tier, version }: CatalogProfile): AgentRecipe {
  const row = { name: id, title: display_name || name, description: description ?? '', tier: tier ?? 'community' }
  return { ...agentRecipe({ ...row, version, category: '', maintainer: '', toolsets: [] }), author: '', unlisted: true }
}

export function useAgentCatalog(entries: AgentCatalogRow[] | undefined, installed: readonly CatalogProfile[]) {
  const feed = useQuery({
    queryKey: ['public-catalog', 'agents'],
    queryFn: async () => parseAgentCatalog(await fetchCatalogJson(`${CATALOG_BASE}/agents.json`)),
    networkMode: 'always',
    staleTime: 30 * 60_000,
    gcTime: 30 * 60_000,
    retry: false
  })
  // Never cache a particular machine’s rows under the shared hosted query key.
  const machine = useMemo(() => {
    try {
      return entries && parseAgentCatalog(entries)
    } catch {
      return undefined
    }
  }, [entries])
  const cards = useMemo(() => {
    if (!feed.data) {
      return feed.isError ? machine : undefined
    }
    // Add checks the card against what the machine will install. Only the ranking stays the feed's.
    const own = new Map(machine?.filter(row => row.bundled).map(row => [row.id, row]))
    return feed.data.map(row => {
      const local = row.bundled || row.newerFormat ? own.get(row.id) : undefined
      return local ? { ...local, featured: row.featured } : row
    })
  }, [feed.data, feed.isError, machine])
  const recalled = installed.filter(
    (copy, index) => copy.recalled && installed.findIndex(other => other.id === copy.id) === index
  )
  const recalledKey = JSON.stringify(recalled)
  const catalog = useMemo(() => {
    const listed = cards ?? []
    const removed = (JSON.parse(recalledKey) as CatalogProfile[]).filter(
      copy => !listed.some(row => row.id === copy.id)
    )
    const rows = [...listed, ...removed.map(recalledRecipe)]
    const ranked = rows.filter(row => row.featured !== undefined).sort((a, b) => a.featured! - b.featured!)
    return {
      cards: rows,
      entriesById: new Map(rows.map(row => [row.id, row])),
      featured: ranked.length ? ranked : rows.slice(0, 3)
    }
  }, [cards, recalledKey])
  return { ...catalog, pending: feed.isPending, failed: !cards && feed.isError, retry: feed.refetch }
}

// Keep the user-facing name distinct from the stable ID that owns chats and routines.
export function profileIdFor(title: string) {
  const id = slugifyProfileName(title)
  return PROFILE_ID_ARG_RE.test(id) && !['default', 'hermes', 'root', 'test', 'sudo', 'tmp'].includes(id) ? id : ''
}

/** Thrown when another agent on the machine already has the name. */
export class AgentNameTaken extends Error {}

/** The agent's own name, or the first free numbered one. A title without a usable ID falls back to the catalog's. */
export function suggestedName(recipe: AgentRecipe, names: readonly string[]) {
  const taken = new Set(names.filter(Boolean).map(name => name.toLowerCase()))
  for (let n = 1; ; n += 1) {
    const suffix = n > 1 ? ` ${n}` : ''
    const title = recipe.name.slice(0, 64 - suffix.length).trimEnd() + suffix
    const id = profileIdFor(title) || profileIdFor(recipe.id + suffix)
    if (!taken.has(id)) {
      return { title, id }
    }
  }
}
