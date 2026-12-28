const MAIN_MODULE_RE = /[\\/]src[\\/]main\.[cm]?[jt]sx?$/

/** Every module `starts` import statically, themselves included. */
function staticGraph(starts, getModuleInfo) {
  const seen = new Set(starts)
  for (const id of seen) for (const next of getModuleInfo(id)?.importedIds ?? []) seen.add(next)
  return seen
}

/** The startup modules that lazy pages use too, by the chunk they go in. Without a group each distinct
 *  set of pages sharing them becomes its own file, about 190 of them, all fetched before the app shows.
 *
 *  Only what `src/main` loads anyway is listed, so no lazy page's code moves into startup. Every module
 *  a listed one imports is listed or in the entry's own graph, and what a package imports goes with the
 *  packages (an alias can point one at `src`), so the chunks form a line (entry, packages, app, main)
 *  and modules still evaluate dependencies first. */
export function startupChunks(moduleIds, getModuleInfo) {
  const chunks = new Map()
  const main = moduleIds.find(id => MAIN_MODULE_RE.test(id))
  if (!main) return chunks
  const entry = staticGraph(moduleIds.filter(id => getModuleInfo(id)?.isEntry), getModuleInfo)
  const lazy = staticGraph(
    moduleIds.filter(id => id !== main && getModuleInfo(id)?.dynamicImporters.length), getModuleInfo)
  const shared = [...staticGraph([main], getModuleInfo)].filter(id => id !== main && !entry.has(id) && lazy.has(id))
  const vendor = staticGraph(shared.filter(id => /[\\/]node_modules[\\/]/.test(id)), getModuleInfo)
  for (const id of shared) chunks.set(id, vendor.has(id) ? 'startup-vendor' : 'startup-app')
  return chunks
}

/** Webapp only: Desktop reads its files from disk, where many small ones cost nothing. */
export function startupChunksPlugin() {
  let chunks = new Map()
  return {
    name: 'hermes:startup-chunks',
    apply: 'build',
    config: () => ({ build: { rolldownOptions: { output: { advancedChunks: { groups: [{
      name: id => chunks.get(id) ?? null,
      // The set is closed already; following dependencies would pull the entry's modules in as well.
      includeDependenciesRecursively: false,
    }] } } } } }),
    renderStart() {
      chunks = startupChunks([...this.getModuleIds()], id => this.getModuleInfo(id))
    },
  }
}
