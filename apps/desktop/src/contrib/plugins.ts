/**
 * Plugin discovery — both delivery modes:
 *
 *  - BUNDLED: every `src/plugins/<name>/plugin.{js,ts,tsx}` default-exporting
 *    a `HermesPlugin` registers automatically (vite glob — drop a folder in).
 *    Heavy TypeScript plugins (`hermes-bots`, `kanban` — ~4.0 MB) load lazily
 *    into async chunks so disabled plugins stay off the boot path and enabled
 *    ones stay out of the entry chunk (#174029). Plain-ESM `.js` SDK plugins
 *    (`radio`, ~43 KB, whose sole dep `@hermes/plugin-sdk` is already imported
 *    by `runtime-loader.ts`) stay eager so their SDK styles settle at module
 *    load while `defaultEnabled: false` keeps `register()` dormant until enabled.
 *  - RUNTIME: the on-disk doors (`<hermes home>/desktop-plugins/<name>/plugin.js`
 *    and the unified-package half `<hermes home>/plugins/<name>/desktop/plugin.js`)
 *    — the agent's/user's doors, watched + hot-reloaded by the runtime loader.
 */

import { trackGatewayEventDisposers } from './events'
import { createPluginContext, declaredCapabilities, type HermesPlugin } from './plugin'
import { pluginActive, publishPlugin } from './plugins-store'
import { watchRuntimePlugins } from './runtime-loader'

const lazyModules = import.meta.glob<{ default: HermesPlugin }>('../plugins/*/plugin.{ts,tsx}')
const eagerSdkModules = import.meta.glob<{ default: HermesPlugin }>('../plugins/*/plugin.js', { eager: true })

interface BundledPluginManifest {
  defaultEnabled: boolean
  description: string
  id: string
  name: string
}

// Lightweight inventory metadata so disabled TS bundled plugins (`kanban`)
// stay off the cold-start bundle and enabled ones (`hermes-bots`) split into
// their own async chunk (#174029).
const BUNDLED_PLUGIN_MANIFESTS: Record<string, BundledPluginManifest> = {
  'hermes-bots': {
    id: 'hermes-bots',
    name: 'Bots',
    description:
      'Bot Mode — a one-chat-per-agent roster with avatars, routines, group chats, and bot-to-bot messaging. Ships with the app; disable here if unwanted.',
    defaultEnabled: true
  },
  kanban: {
    id: 'kanban',
    name: 'Kanban',
    description: 'Multi-agent task board — board page, sidebar entry, and a live in-flight count in the status bar.',
    defaultEnabled: false
  }
}

function pluginIdFromPath(path: string): string | null {
  const match = path.match(/\.\.\/plugins\/([^/]+)\/plugin\.(?:js|ts|tsx)$/)

  return match ? match[1] : null
}

function registerPluginInstance(plugin: HermesPlugin, disposers: (() => void)[]): void {
  const capabilities = declaredCapabilities(plugin)
  const record = {
    id: plugin.id,
    name: plugin.name ?? plugin.id,
    description: plugin.description,
    capabilities,
    kind: 'bundled' as const
  }

  try {
    trackGatewayEventDisposers(
      dispose => disposers.push(dispose),
      () => plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose), capabilities))
    )
    publishPlugin({ ...record, status: 'loaded' })
  } catch (error) {
    console.error(`[plugins] ${plugin.id} failed to register`, error)
    publishPlugin({
      ...record,
      status: 'error',
      error: error instanceof Error ? error.message : String(error)
    })
  }
}

function registerEagerBundledPlugin(path: string, plugin: HermesPlugin | undefined): void {
  if (!plugin?.id || typeof plugin.register !== 'function') {
    console.warn(`[plugins] ${path} has no valid default HermesPlugin export — skipped`)

    return
  }

  const capabilities = declaredCapabilities(plugin)
  const record = {
    id: plugin.id,
    name: plugin.name ?? plugin.id,
    description: plugin.description,
    capabilities,
    kind: 'bundled' as const
  }

  let disposers: (() => void)[] = []

  const activate = () => {
    disposers.forEach(dispose => dispose())
    disposers = []
    registerPluginInstance(plugin, disposers)
  }

  const deactivate = () => {
    disposers.forEach(dispose => dispose())
    disposers = []
  }

  publishPlugin({ ...record, status: 'disabled' }, { activate, deactivate })

  if (pluginActive(plugin.id, plugin.defaultEnabled ?? true)) {
    activate()
  }
}

function registerLazyBundledPlugin(path: string, loadModule: () => Promise<{ default: HermesPlugin }>): void {
  const dirId = pluginIdFromPath(path)

  if (!dirId) {
    return
  }

  const manifest = BUNDLED_PLUGIN_MANIFESTS[dirId] ?? {
    id: dirId,
    name: dirId,
    defaultEnabled: true,
    description: ''
  }

  let cachedPlugin: HermesPlugin | null = null
  let disposers: (() => void)[] = []
  let generation = 0

  const record = {
    id: manifest.id,
    name: manifest.name,
    description: manifest.description || undefined,
    kind: 'bundled' as const
  }

  const activate = async (): Promise<void> => {
    const currentGen = ++generation

    disposers.forEach(dispose => dispose())
    disposers = []

    let plugin = cachedPlugin

    if (!plugin) {
      try {
        const mod = await loadModule()
        const candidate = mod.default

        if (!candidate?.id || typeof candidate.register !== 'function') {
          console.warn(`[plugins] ${path} has no valid default HermesPlugin export — skipped`)

          return
        }

        cachedPlugin = candidate
        plugin = candidate
      } catch (error) {
        if (currentGen !== generation) {
          return
        }

        console.error(`[plugins] ${manifest.id} failed to load`, error)
        publishPlugin({ ...record, status: 'error', error: error instanceof Error ? error.message : String(error) })

        return
      }
    }

    if (currentGen !== generation) {
      return
    }

    registerPluginInstance(plugin, disposers)
  }

  const deactivate = () => {
    generation++
    disposers.forEach(dispose => dispose())
    disposers = []
  }

  publishPlugin({ ...record, status: 'disabled' }, { activate, deactivate })

  if (pluginActive(manifest.id, manifest.defaultEnabled)) {
    void activate()
  }
}

// One-shot init guard. Contributions themselves register by id (re-registering
// is idempotent), but the disk-door watcher setup below (watchRuntimePlugins)
// must NOT run twice — so discovery is guarded to a single pass, not re-run on
// HMR.
let loaded = false

export function discoverBundledPlugins(): void {
  if (loaded) {
    return
  }

  loaded = true

  for (const [path, mod] of Object.entries(eagerSdkModules)) {
    registerEagerBundledPlugin(path, mod.default)
  }

  for (const [path, loadModule] of Object.entries(lazyModules)) {
    registerLazyBundledPlugin(path, loadModule)
  }

  // The SELF-MAINTAINING disk door (fs-watched hot reloads, slow folder
  // reconciliation) — the runtime loader pipeline's real, shipping consumer.
  watchRuntimePlugins()
}
