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

const modules = import.meta.glob<{ default: HermesPlugin }>('../plugins/*/plugin.{js,ts,tsx}')

interface BundledPluginManifest {
  defaultEnabled: boolean
  description: string
  id: string
  name: string
}

// Lightweight inventory metadata so disabled bundled plugins (`kanban`, `radio`)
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
  },
  radio: {
    id: 'radio',
    name: 'Radio',
    description: 'Free live radio with pinned stations, search, and an audio-reactive waveform.',
    defaultEnabled: false
  }
}

function pluginIdFromPath(path: string): string | null {
  const match = path.match(/\.\.\/plugins\/([^/]+)\/plugin\.(?:js|ts|tsx)$/)

  return match ? match[1] : null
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

  for (const [path, loadModule] of Object.entries(modules)) {
    const dirId = pluginIdFromPath(path)

    if (!dirId) {
      continue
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

      const capabilities = declaredCapabilities(plugin)
      const resolvedRecord = {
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
        publishPlugin({ ...resolvedRecord, status: 'loaded' })
      } catch (error) {
        console.error(`[plugins] ${plugin.id} failed to register`, error)
        publishPlugin({
          ...resolvedRecord,
          status: 'error',
          error: error instanceof Error ? error.message : String(error)
        })
      }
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

  // The SELF-MAINTAINING disk door (fs-watched hot reloads, slow folder
  // reconciliation) — the runtime loader pipeline's real, shipping consumer.
  watchRuntimePlugins()
}
