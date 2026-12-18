/**
 * Plugin discovery — both delivery modes:
 *
 *  - BUNDLED: every `src/plugins/<name>/plugin.{js,ts,tsx}` default-exporting
 *    a `HermesPlugin` registers automatically (vite glob — drop a folder in).
 *    `hermes-bots` (Bot Mode) ships in-tree and is ON by default; other
 *    reference/demo plugins live in the companion `hermes-example-plugins`
 *    repo. `.js` entries are SDK-consumer plugins adopted from standalone
 *    repos — they keep the plain-ESM plugin.js form so the file stays
 *    loadable by older desktops' runtime door too.
 *  - RUNTIME: the on-disk doors (`<hermes home>/desktop-plugins/<name>/plugin.js`
 *    and the unified-package half `<hermes home>/plugins/<name>/desktop/plugin.js`)
 *    — the agent's/user's doors, watched + hot-reloaded by the runtime loader.
 */

import { trackGatewayEventDisposers } from './events'
import { createPluginContext, declaredCapabilities, type HermesPlugin } from './plugin'
import { pluginActive, publishPlugin } from './plugins-store'
import { watchRuntimePlugins } from './runtime-loader'

interface LazyBundledPluginSpec {
  defaultEnabled: boolean
  description?: string
  id: string
  load: () => Promise<{ default: HermesPlugin }>
  name: string
}

const radioPluginLoaders = import.meta.glob<{ default: HermesPlugin }>('../plugins/radio/plugin.js')

// Opt-in bundled plugins (`defaultEnabled: false`) stay off the cold-boot JS
// graph until the user enables them: inventory metadata publishes synchronously
// so Settings ▸ Plugins shows them right away, and their code + i18n chunks
// only download when activated.
const LAZY_BUNDLED_PLUGINS: readonly LazyBundledPluginSpec[] = [
  {
    defaultEnabled: false,
    description: 'Multi-agent task board — board page, sidebar entry, and a live in-flight count in the status bar.',
    id: 'kanban',
    load: () => import('../plugins/kanban/plugin'),
    name: 'Kanban'
  },
  {
    defaultEnabled: false,
    description: 'Free live radio with pinned stations, search, and an audio-reactive waveform.',
    id: 'radio',
    load: () => {
      const loader = radioPluginLoaders['../plugins/radio/plugin.js']

      if (!loader) {
        return Promise.reject(new Error('Bundled radio plugin module not found'))
      }

      return loader()
    },
    name: 'Radio'
  }
]

const modules = import.meta.glob<{ default: HermesPlugin }>(
  ['../plugins/*/plugin.{js,ts,tsx}', '!../plugins/kanban/plugin.tsx', '!../plugins/radio/plugin.js'],
  { eager: true }
)

// One-shot init guard. Contributions themselves register by id (re-registering
// is idempotent), but the disk-door watcher setup below (watchRuntimePlugins)
// must NOT run twice — so discovery is guarded to a single pass, not re-run on
// HMR.
let loaded = false

function registerLazyBundledPlugin(spec: LazyBundledPluginSpec): void {
  const baseRecord = {
    capabilities: undefined as string[] | undefined,
    description: spec.description,
    id: spec.id,
    kind: 'bundled' as const,
    name: spec.name
  }

  let disposers: (() => void)[] = []
  let activationToken = 0

  const deactivate = () => {
    activationToken += 1
    disposers.forEach(dispose => dispose())
    disposers = []
  }

  const activate = async () => {
    const token = ++activationToken
    disposers.forEach(dispose => dispose())
    disposers = []

    try {
      const mod = await spec.load()

      if (token !== activationToken) {
        return
      }

      const plugin = mod.default

      if (!plugin?.id || typeof plugin.register !== 'function') {
        throw new Error(`bundled plugin "${spec.id}" has no valid default HermesPlugin export`)
      }

      const capabilities = declaredCapabilities(plugin)
      const record = {
        ...baseRecord,
        capabilities,
        description: plugin.description ?? baseRecord.description,
        name: plugin.name ?? baseRecord.name
      }

      trackGatewayEventDisposers(
        dispose => disposers.push(dispose),
        () => plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose), capabilities))
      )
      publishPlugin({ ...record, status: 'loaded' })
    } catch (error) {
      if (token !== activationToken) {
        return
      }

      console.error(`[plugins] ${spec.id} failed to register`, error)
      publishPlugin({ ...baseRecord, status: 'error', error: error instanceof Error ? error.message : String(error) })
    }
  }

  publishPlugin({ ...baseRecord, status: 'disabled' }, { activate, deactivate })

  if (pluginActive(spec.id, spec.defaultEnabled)) {
    void activate()
  }
}

export function discoverBundledPlugins(): void {
  if (loaded) {
    return
  }

  loaded = true

  for (const spec of LAZY_BUNDLED_PLUGINS) {
    registerLazyBundledPlugin(spec)
  }

  for (const [path, mod] of Object.entries(modules)) {
    const plugin = mod.default

    if (!plugin?.id || typeof plugin.register !== 'function') {
      console.warn(`[plugins] ${path} has no valid default HermesPlugin export — skipped`)

      continue
    }

    // Same inventory + live-toggle contract as runtime plugins: each bundled
    // plugin publishes a record with activate/deactivate handles, and a
    // persisted disable survives boots by skipping registration here.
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

      try {
        trackGatewayEventDisposers(
          dispose => disposers.push(dispose),
          () => plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose), capabilities))
        )
        publishPlugin({ ...record, status: 'loaded' })
      } catch (error) {
        console.error(`[plugins] ${plugin.id} failed to register`, error)
        publishPlugin({ ...record, status: 'error', error: error instanceof Error ? error.message : String(error) })
      }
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

  // The SELF-MAINTAINING disk door (fs-watched hot reloads, slow folder
  // reconciliation) — the runtime loader pipeline's real, shipping consumer.
  watchRuntimePlugins()
}
