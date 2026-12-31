import { skillCatalogInstallIdentifier } from '@hermes/shared'
import { queryOptions, useQuery } from '@tanstack/react-query'

import { CATALOG_ORIGIN } from '@/lib/plugin-catalog'
import { queryClient } from '@/lib/query-client'
import type { CatalogManagedInstallation, CatalogProvider } from '@/types/skill-catalog'

import { curatedFeaturedRank, curationOwnsArtwork, officialCatalogArtwork } from './catalog-curation'

export type CatalogKind = 'skills' | 'plugins'

/** A listed instruction file (skill or rule): readable before install, never imported. */
export interface CatalogComponentFile {
  name: string
  summary: string
  path: string
  /** Raw file at the commit the inventory was listed for; '' when it cannot be fetched from a known host. */
  previewUrl: string
}

/** The catalog listing's declared inventory. A kind left `null` was not listed: unknown, not empty. */
export interface CatalogComponents {
  /** The commit the inventory describes. */
  sha: string
  /** The entry's pin is still that commit; false once the pin moved without a new inventory. */
  current: boolean
  skills: CatalogComponentFile[] | null
  rules: CatalogComponentFile[] | null
  hooks: string[] | null
  mcpServers: string[] | null
}

export interface CatalogEntry {
  id: string
  name: string
  description: string
  overview: string
  category: string
  categoryLabel: string
  source: string
  provider?: CatalogProvider
  management?: CatalogManagedInstallation
  author: string
  identifier: string
  installIdentifier?: string | null
  repo: string
  sha: string
  subdir: string
  version: string
  requiresHermes: string
  tags: string[]
  platforms: string[]
  requirements: string[]
  tools: string[]
  hooks: string[]
  middleware?: string[]
  /** Plugins: the listing's component inventory; `null` when the listing declares none. */
  components?: CatalogComponents | null
  commands?: string[]
  license?: string
  sourceUrl: string | null
  docsUrl: string | null
  /** Catalog-provided media, restricted to the same GitHub hosts as the website. */
  imageUrl: string | null
  screenshots?: string[]
  addedAt?: string
  /** Installed skill the user locked against agent edits. */
  locked?: boolean
  /** Installed skill's use count (skills only). */
  usage?: number
  /** Installed entry with a newer upstream version. */
  updateAvailable?: boolean
  updatedAt?: string
  stars: number | null
  /** 1-based curated hero rank from the catalog feed (`catalog-curation.json`). */
  featured?: number
  search: string
  /** Name and identifier in search form (see `searchText`), for name-first ranking. */
  searchNames: string[]
  /** Tools, commands, category, author and tags in search form, the ranker's metadata tier. */
  searchMetadata: string
}

// The public domain redirects here without CORS headers on the redirect.
// Use the docs' actual static host, not GitHub's API or repository endpoints.
const CATALOG_BASE = 'https://nousresearch.github.io/hermes-agent/docs/api'
/** A download with no new bytes for this long is aborted (inactivity, not total time). */
const CATALOG_STALL_MS = 60_000
const text = (value: unknown): string => (typeof value === 'string' ? value : '')
const strings = (value: unknown): string[] => (Array.isArray(value) ? value.filter(v => typeof v === 'string') : [])

const IMAGE_HOSTS = new Set(['raw.githubusercontent.com', 'github.com'])

// URL.parse, not `new URL` in try/catch: most skill rows carry no repo or docs
// URL, and 200k thrown TypeErrors cost ~0.7s of main thread per catalog load.
const parseUrl = (value: unknown) => URL.parse(text(value))

/** Mirrors scripts/validate_plugin_catalog.py: https on a GitHub host, else no image. */
export function catalogImageUrl(value: unknown): string | null {
  const url = parseUrl(value)
  const host = url?.hostname.toLowerCase() ?? ''

  return url?.protocol === 'https:' && (IMAGE_HOSTS.has(host) || host.endsWith('.githubusercontent.com'))
    ? url.href
    : null
}

function webUrl(value: unknown): string | null {
  const url = parseUrl(value)

  return url?.protocol === 'https:' || url?.protocol === 'http:' ? url.href : null
}

const SHA = /^[0-9a-f]{40}$/

/** Only raw files on the catalog's GitHub/GitLab hosts are ever fetched for a preview. */
function previewUrl(value: unknown): string {
  const url = parseUrl(value)
  const host = url?.hostname.toLowerCase()

  return url?.protocol === 'https:' && (host === 'raw.githubusercontent.com' || host === 'gitlab.com') ? url.href : ''
}

function componentFiles(value: unknown): CatalogComponentFile[] | null {
  if (!Array.isArray(value)) {
    return null
  }

  return value
    .filter(item => item && typeof item === 'object' && text(item.name))
    .map(item => ({ name: text(item.name), summary: text(item.summary), path: text(item.path), previewUrl: previewUrl(item.previewUrl) }))
}

const listedNames = (value: unknown): string[] | null => (Array.isArray(value) ? strings(value) : null)

/** The feed's `components` block; anything malformed reads as "no inventory listed". */
export function catalogComponents(value: unknown, pin: string): CatalogComponents | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const raw = value as Record<string, unknown>
  const sha = text(raw.sha).toLowerCase()

  if (!SHA.test(sha)) {
    return null
  }

  return {
    sha,
    // Recomputed here, not trusted from the feed: the inventory is current only for the pin the entry installs.
    current: sha === pin.toLowerCase(),
    skills: componentFiles(raw.skills),
    rules: componentFiles(raw.rules),
    hooks: listedNames(raw.hooks),
    mcpServers: listedNames(raw.mcpServers)
  }
}

/** Display form of a source or category id: domains stay verbatim (`browse.sh`),
 *  slugs read as words (`software-development` → `Software Development`). */
export const catalogLabel = (value: string) =>
  value.includes('.') ? value : value.replace(/[-_]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase())

/** The author line beside the source badge: empty when there is no author or it would only repeat the badge.
 *  A provider row's badge is its provider label (`catalog-metadata.tsx`), so that label counts as the badge too. */
export const catalogAuthor = ({ author, source, provider }: Pick<CatalogEntry, 'author' | 'source'> & Partial<Pick<CatalogEntry, 'provider'>>) => {
  const badge = (provider?.label ?? catalogLabel(source)).toLowerCase()

  return author.toLowerCase() === badge || author.toLowerCase() === catalogLabel(source).toLowerCase() ? '' : author
}

const isoDate = (value: unknown) => (Number.isFinite(Date.parse(text(value))) ? text(value) : undefined)

/** Search form of text or a query: lowercase, `-`/`_` read as spaces, whitespace collapsed. */
export function searchText(value: string) {
  const lower = value.toLowerCase()

  // Most names are already plain words; skip the regex pass over a 100k-row feed when nothing changes.
  return /[-_\s]/.test(lower) ? lower.replace(/[-_\s]+/g, ' ').trim() : lower
}

/** Name and identifier in search form, once each (they are usually the same slug). */
function searchNames(name: string, identifier: string) {
  const byName = searchText(name)
  const byIdentifier = identifier === name ? byName : searchText(identifier)

  return byIdentifier === byName ? [byName] : [byName, byIdentifier]
}

/** Where an entry points: install id, source/docs links, artwork. */
function catalogLinks(kind: CatalogKind, row: any, rawName: string, source: string) {
  return {
    installIdentifier:
      kind === 'skills'
        ? skillCatalogInstallIdentifier({
            name: rawName,
            source,
            identifier: text(row.identifier),
            installIdentifier: text(row.installIdentifier)
          })
        : null,
    sourceUrl: webUrl(row.repo || row.sourceUrl),
    docsUrl:
      webUrl(row.docsUrl) || (text(row.docsPath) ? `${CATALOG_ORIGIN}/docs/user-guide/skills/${text(row.docsPath)}` : null),
    imageUrl: curationOwnsArtwork(kind, row) ? officialCatalogArtwork(kind, row) : catalogImageUrl(row.image),
    screenshots:
      kind === 'plugins'
        ? strings(row.screenshots)
            .map(catalogImageUrl)
            .filter((url): url is string => url !== null)
        : []
  }
}

/** Ranking signals: dates, stars, curated rank. */
function catalogSignals(kind: CatalogKind, row: any) {
  return {
    addedAt: isoDate(row.addedAt),
    updatedAt: isoDate(row.updatedAt),
    stars: typeof row.stars === 'number' && Number.isFinite(row.stars) ? row.stars : null,
    featured: typeof row.featured === 'number' && row.featured > 0 ? row.featured : curatedFeaturedRank(kind, row)
  }
}

function catalogEntry(kind: CatalogKind, row: any): CatalogEntry {
  const rawName = text(row.name)
  // Registry rows occasionally carry a stray front-matter delimiter ("---")
  // as their name; show the slug instead of a blank title.
  const name = /[\p{L}\p{N}]/u.test(rawName) ? rawName : text(row.identifier) || rawName
  const source = text(kind === 'plugins' ? row.tier : row.source)
  const identifier = text(row.identifier) || rawName
  const caps = row.capabilities ?? {}
  const category = text(row.category) || 'uncategorized'
  const categoryLabel = text(row.categoryLabel) || category
  const tags = strings(row.tags)
  const tools = strings(caps.providesTools)
  const hooks = strings(caps.providesHooks)
  const middleware = strings(caps.providesMiddleware)
  const commands = strings(row.commands)
  const platforms = strings(row.platforms)
  const requirements = strings(kind === 'plugins' ? caps.requiresEnv : row.envVars)
  const author = text(row.maintainer ?? row.author)
  const description = text(row.description)

  return {
    ...(row.provider ? { provider: row.provider as CatalogProvider } : {}),
    id: row.provider ? identifier : `${source}:${identifier}`,
    name,
    description,
    overview: text(row.overview),
    category,
    categoryLabel,
    source,
    author,
    identifier,
    repo: text(row.repo),
    sha: text(row.sha),
    subdir: text(row.subdir),
    version: text(row.version),
    requiresHermes: text(row.requiresHermes),
    tags,
    tools,
    hooks,
    middleware,
    components: kind === 'plugins' ? catalogComponents(row.components, text(row.sha)) : null,
    commands,
    license: text(row.license) || undefined,
    platforms,
    requirements,
    ...catalogLinks(kind, row, rawName, source),
    ...catalogSignals(kind, row),
    search: [
      name,
      identifier,
      catalogLabel(name),
      description,
      text(row.overview),
      author,
      category,
      categoryLabel,
      source,
      ...tags,
      ...tools,
      ...hooks,
      ...platforms,
      ...requirements,
      ...commands,
      ...middleware
    ]
      .filter(Boolean)
      .join(' ')
      .toLowerCase(),
    // Normalized once here, off the typing path: per-keystroke normalization of a 100k-row feed
    // cost ~180 ms on a one-letter search. The display label (`catalogLabel`) normalizes to the
    // same text as the name, so name and identifier cover it.
    searchNames: searchNames(name, identifier),
    searchMetadata: searchText([...tools, ...commands, category, categoryLabel, author, ...tags].filter(Boolean).join(' '))
  }
}

export function parseCatalog(kind: CatalogKind, data: unknown): CatalogEntry[] {
  if (!Array.isArray(data)) {
    throw new Error('Invalid catalog response')
  }

  const entries = new Map<string, CatalogEntry>()

  for (const row of data) {
    if (row && typeof row === 'object' && text(row.name)) {
      const entry = catalogEntry(kind, row)

      entries.set(entry.id, entry)
    }
  }

  return [...entries.values()]
}

export async function fetchCatalog(kind: CatalogKind): Promise<CatalogEntry[]> {
  // Bound inactivity, not total transfer time: a large skills snapshot can
  // take minutes on a healthy slow connection. Headers and each body chunk
  // get the same deadline; an actually stalled download still terminates.
  const controller = new AbortController()
  let timer: ReturnType<typeof setTimeout> | undefined

  const armDeadline = () => {
    clearTimeout(timer)
    timer = setTimeout(() => controller.abort(), CATALOG_STALL_MS)
  }

  armDeadline()

  try {
    // Same published snapshots as the docs galleries; no per-entry fan-out.
    const response = await fetch(`${CATALOG_BASE}/${kind}.json`, {
      credentials: 'omit',
      signal: controller.signal
    })

    if (!response.ok) {
      throw new Error(`Catalog HTTP ${response.status}`)
    }

    if (!response.body) {
      return parseCatalog(kind, await response.json())
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    const chunks: string[] = []
    armDeadline()

    try {
      while (true) {
        const { done, value } = await reader.read()

        if (done) {
          break
        }

        if (value.byteLength > 0) {
          armDeadline()
        }

        chunks.push(decoder.decode(value, { stream: true }))
      }
    } finally {
      reader.releaseLock()
    }

    clearTimeout(timer)
    chunks.push(decoder.decode())

    return parseCatalog(kind, JSON.parse(chunks.join('')))
  } catch (error) {
    // Chromium can turn our abort into "The user aborted a request." The
    // controller, not that browser-dependent exception name, owns the cause.
    if (controller.signal.aborted) {
      throw new Error(`Catalog download timed out after ${CATALOG_STALL_MS / 1000} seconds without progress. Please try again.`)
    }

    throw error
  } finally {
    clearTimeout(timer)
  }
}

const catalogQuery = (kind: CatalogKind) =>
  queryOptions({
    queryKey: ['public-catalog', kind],
    queryFn: () => fetchCatalog(kind),
    staleTime: 30 * 60_000,
    // The skills snapshot parses to ~100k rows; release it once the page has
    // been left long enough that a revisit is a fresh browse anyway.
    gcTime: 30 * 60_000,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    refetchOnMount: false,
    retryOnMount: false,
    retry: false
  })

export function useCatalog(kind: CatalogKind, wanted = true) {
  return useQuery({
    ...catalogQuery(kind),
    // A failed catalog stays parked across remounts (tab switches) until the
    // user explicitly chooses Try again. A page that lists only what is installed never asks.
    enabled: query => wanted && query.state.status !== 'error'
  })
}

/** Warm a catalog while the browser is idle so switching tabs doesn't pay the fetch + parse. */
export function prefetchCatalogWhenIdle(kind: CatalogKind) {
  const prefetch = () => void queryClient.prefetchQuery(catalogQuery(kind))

  if (typeof window.requestIdleCallback === 'function') {
    let cancelled = false

    const id = window.requestIdleCallback(() => {
      if (!cancelled) {
        prefetch()
      }
    }, { timeout: 5_000 })

    return () => {
      cancelled = true

      if (typeof window.cancelIdleCallback === 'function') {
        window.cancelIdleCallback(id)
      }
    }
  }

  const id = window.setTimeout(prefetch, 0)

  return () => {
    window.clearTimeout(id)
  }
}
