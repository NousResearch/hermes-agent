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
import {
  $bundledPluginDecisions,
  bundledPluginActive,
  patchPlugin,
  publishPlugin,
  seedBundledDecisions
} from './plugins-store'
import { watchRuntimePlugins } from './runtime-loader'

const modules = import.meta.glob<{ default: HermesPlugin }>('../plugins/*/plugin.{js,ts,tsx}', { eager: true })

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

  const plugins = Object.entries(modules).flatMap(([path, mod]) => {
    const plugin = mod.default

    if (!plugin?.id || typeof plugin.register !== 'function') {
      console.warn(`[plugins] ${path} has no valid default HermesPlugin export — skipped`)

      return []
    }

    return [{ path, plugin }]
  })

  // A bundled plugin's switch is the machine's, shared with every Webapp origin. Discovery adopts
  // the per-origin choices made before that map existed, so upgrading the desktop app does not
  // silently turn a plugin off in its browser-hosted sibling (#166985).
  seedBundledDecisions(plugins.map(({ plugin }) => plugin.id))

  const reconcile: Array<() => void> = []

  for (const { plugin } of plugins) {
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
    let active = false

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

    // One idempotent apply path: a local toggle, discovery's first pass, and a shared change
    // from another window (Desktop vs Webapp) all land here, so an already-open window starts
    // or stops the plugin live instead of waiting for a reload (#167887 review).
    const apply = (enabled: boolean) => {
      if (enabled === active) {
        return
      }

      active = enabled

      if (enabled) {
        activate()
      } else {
        deactivate()
        patchPlugin(record.id, { status: 'disabled' })
      }
    }

    const applyEffective = () => apply(bundledPluginActive(plugin.id, plugin.defaultEnabled ?? true))

    publishPlugin({ ...record, status: 'disabled' }, { activate, deactivate, setActive: apply })
    applyEffective()
    reconcile.push(applyEffective)
  }

  // `persistentAtom` refreshes the shared map when another window writes it; discovery only
  // read the switch once before this, which left the plugin running (or missing) until reload.
  $bundledPluginDecisions.listen(() => {
    for (const applyEffective of reconcile) {
      applyEffective()
    }
  })

  // The SELF-MAINTAINING disk door (fs-watched hot reloads, slow folder
  // reconciliation) — the runtime loader pipeline's real, shipping consumer.
  watchRuntimePlugins()
}
