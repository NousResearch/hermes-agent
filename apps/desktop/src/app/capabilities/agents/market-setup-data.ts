import { hashKey } from '@tanstack/react-query'

import type { CatalogPluginReport, CatalogRequirement, CatalogSetup, CatalogUpdate } from '@/api/profiles'

import { catalogLabel } from '../catalog/catalog-data'

import { type AppPackDependency, type AppPackOwner, appPackPlugin, type AppPackUpdate } from './app-pack'
import type { AgentRecipe } from './catalog'

export function validateSetup(data: CatalogSetup, recipe: AgentRecipe, profile?: string) {
  if (
    data.id !== recipe.id ||
    data.name !== (profile ?? null) ||
    !Array.isArray(data.plugins) ||
    !Array.isArray(data.requirements)
  ) {
    throw new Error('Unexpected agent setup')
  }
  if (profile) {
    if (data.plugins.some(row => row.profile !== profile)) {
      throw new Error('Unexpected plugin owner')
    }
  } else if (
    (recipe.version && recipe.version !== data.version) ||
    recipe.plugins.some(decl => !data.plugins.some(row => sameRequirement(row, decl)))
  ) {
    throw new Error('Agent preview changed')
  }
  return data
}

/** The catalog can move between two reads. What an agent asks for is the name and whether it needs it. */
export function sameRequirement(row: CatalogPluginReport, item: { name: string; required?: boolean }) {
  return row.name === item.name && row.required === (item.required !== false)
}

export function samePlugin(row: CatalogPluginReport, item: { name: string; ref?: string; required?: boolean }) {
  return sameRequirement(row, item) && row.ref === item.ref
}

function requirement(row: CatalogRequirement, installed: boolean): AppPackDependency {
  const base: AppPackDependency = {
    kind: row.kind,
    name: row.name,
    title: row.title,
    description: row.description,
    required: row.required !== false,
    status: 'unknown',
    ...(row.kind === 'mcp' ? { server: row } : {})
  }
  if (!installed) {
    return base
  }
  const missingEnv = row.missing_env?.length
    ? row.missing_env
    : row.kind === 'env' && row.status === 'needs_setup'
      ? [row.name]
      : []
  if (row.status === 'ready' && !missingEnv.length) {
    return { ...base, status: 'ready' }
  }
  // Connections and MCP have owner-specific management even when liveness is unknown.
  if (row.kind === 'env' && !missingEnv.length) {
    return base
  }
  return { ...base, status: missingEnv.length ? 'needsCredentials' : 'unknown', action: 'configure', missingEnv }
}

export function reportedPlugin(owner: AppPackOwner | null, row: CatalogPluginReport): AppPackDependency {
  const item = appPackPlugin(owner, row, row)
  // Restart and configuration are independent. Keep the pending label and
  // allow the user to supply missing keys on this copy before the restart.
  if (item.status === 'restart' && row.status === 'needs_setup' && row.installed && row.missing_env?.length) {
    return { ...item, action: 'configure', missingEnv: row.missing_env }
  }
  return item
}

/** Catalog declarations are disclosure only. Never synthesize actionable rows
 * from hosted data, nor merge a different release into an installed receipt. */
export function setupItems(recipe: AgentRecipe, data: CatalogSetup | undefined, owner: AppPackOwner | null) {
  const rows: AppPackDependency[] = (data?.plugins ?? []).map(row => reportedPlugin(owner, row))
  for (const row of data?.requirements ?? []) {
    if (['env', 'mcp', 'connector'].includes(row.kind)) {
      rows.push(requirement(row, Boolean(owner)))
    }
  }
  if (!owner || !data || data.version === recipe.version) {
    const declared: AppPackDependency[] = [
      ...recipe.plugins.map(row =>
        appPackPlugin(null, {
          name: row.name,
          required: row.required !== false,
          ref: row.ref,
          description: row.description
        })
      ),
      ...recipe.connectors.map(row => ({
        kind: 'connector' as const,
        name: row.slug,
        title: row.name || catalogLabel(row.slug),
        description: row.description,
        required: row.required === true
      })),
      ...recipe.mcpServers.map(row => ({
        kind: 'mcp' as const,
        name: row.name,
        description: row.description,
        required: row.required === true,
        server: row
      })),
      ...recipe.envRequires.map(row => ({
        kind: 'env' as const,
        name: row.name,
        description: row.description,
        required: row.required !== false
      }))
    ]
    for (const item of declared) {
      const row = rows.find(row => row.kind === item.kind && row.name === item.name)
      if (!row) {
        rows.push(item)
      } else if (!owner && !row.server?.command && !row.server?.url) {
        // An older backend names the server only. The listing being reviewed says what it does.
        row.server = item.server
      }
    }
  }
  return rows
}

export function updatePreview(
  update: CatalogUpdate,
  eligible: boolean,
  listed: readonly { id: string; name: string }[]
): AppPackUpdate {
  // A routine the review describes goes by the name the copy gives it.
  const names = [...listed, ...(update.routines ?? [])].map(row => [row.id, row.name] as const)
  return {
    from: update.installed_version,
    to: update.version,
    reviewId: update.token,
    changes: update.changes,
    requiredEnv: update.required_env,
    preserved: update.preserved,
    conflicts: update.conflicts,
    retired: update.retired,
    removedDependencies: update.removed_dependencies,
    activeRoutines: update.active_routines,
    routines: update.routines,
    routineNames: new Map(names),
    sourceChange: update.source_change,
    canApply: update.can_apply === true && eligible
  }
}

// A local skip applies to this state only. A newly disabled, configured or
// recalled plugin must show its real status instead of an earlier decision.
export function decisionKey(item: AppPackDependency) {
  return hashKey([
    item.kind,
    item.name,
    item.ref,
    item.identifier,
    item.required,
    item.action,
    item.pluginKey,
    item.installedRef,
    item.requiresEnv,
    item.missingEnv,
    item.pendingCapabilities,
    item.server?.enabled
  ])
}
