const MAIN_MODULE_RE = /(?:^|[\\/])src[\\/]main\.[cm]?[jt]sx?$/
const ASSET_TAG_REF_RE = /<(?:link|script)\b[^>]*\b(?:href|src)=["']([^"']+)["'][^>]*>/gi

// Bounded to 2 JS + 1 CSS (3 preloads): they share HTTP/1.1's 6 connections with the entry's own
// preloads and bootRenderer's GET /api/ui-preferences, and 5+ JS preloads starved that GET past its timeout.
export const DEFAULT_MAX_JS_PRELOADS = 2
export const DEFAULT_MAX_CSS_PRELOADS = 1

function byteLengthOf(source) {
  if (typeof source === 'string') return Buffer.byteLength(source, 'utf8')
  if (source && typeof source.byteLength === 'number') return source.byteLength
  return 0
}

function normalizeAssetRef(href, base) {
  const clean = String(href).split(/[?#]/)[0]
  if (/^[a-z]+:|^\/\//i.test(clean)) return null
  if (base && base !== './' && base !== '/' && clean.startsWith(base)) {
    return clean.slice(base.length).replace(/^\/+/, '')
  }
  return clean.replace(/^\.?\//, '')
}

function collectExistingAssetRefs(html, base) {
  const refs = new Set()
  for (const [, raw] of String(html ?? '').matchAll(ASSET_TAG_REF_RE)) {
    const normalized = normalizeAssetRef(raw, base)
    if (normalized) refs.add(normalized)
  }
  return refs
}

export function formatAssetHref(base, fileName) {
  const rel = String(fileName).replace(/^\/+/, '')
  if (!base || base === './') return `./${rel}`
  return `${base.endsWith('/') ? base : `${base}/`}${rel}`
}

function isMainChunk(chunk) {
  if (!chunk || chunk.type !== 'chunk') return false
  if (typeof chunk.facadeModuleId === 'string' && MAIN_MODULE_RE.test(chunk.facadeModuleId)) return true
  return Array.isArray(chunk.moduleIds) && chunk.moduleIds.some(id => typeof id === 'string' && MAIN_MODULE_RE.test(id))
}

function walkStaticGraph(bundle, startFile) {
  const visited = new Set()
  const js = []
  const css = new Set()

  function visit(fileName) {
    if (visited.has(fileName)) return
    visited.add(fileName)
    const item = bundle[fileName]
    if (!item || item.type !== 'chunk') return
    js.push(fileName)
    const importedCss = item.viteMetadata?.importedCss
    if (importedCss) {
      for (const cssFile of importedCss) css.add(cssFile)
    }
    for (const dep of item.imports ?? []) visit(dep)
  }

  visit(startFile)
  return { js, css: [...css] }
}

export function selectMainPreloads(
  bundle,
  { existingHrefs = new Set(), maxJs = DEFAULT_MAX_JS_PRELOADS, maxCss = DEFAULT_MAX_CSS_PRELOADS } = {}
) {
  if (!bundle || typeof bundle !== 'object') return { js: [], css: [] }

  const entries = Object.values(bundle).filter(item => item?.type === 'chunk' && item.isEntry)
  const entryStaticJs = new Set()
  let mainFile = null

  for (const entry of entries) {
    for (const file of walkStaticGraph(bundle, entry.fileName).js) {
      entryStaticJs.add(file)
    }
    if (!mainFile) {
      for (const dyn of entry.dynamicImports ?? []) {
        if (isMainChunk(bundle[dyn])) {
          mainFile = dyn
          break
        }
      }
    }
  }

  if (!mainFile) return { js: [], css: [] }

  const { js: staticJs, css: staticCss } = walkStaticGraph(bundle, mainFile)
  const bySizeDesc = (getSize) => (a, b) => getSize(b) - getSize(a) || (a < b ? -1 : a > b ? 1 : 0)

  const jsLimit = Math.max(0, maxJs)
  const selectedJs = []
  if (jsLimit > 0 && !entryStaticJs.has(mainFile) && !existingHrefs.has(mainFile)) {
    selectedJs.push(mainFile)
  }
  const extraJs = staticJs
    .filter(file => file !== mainFile && !entryStaticJs.has(file) && !existingHrefs.has(file))
    .sort(bySizeDesc(file => byteLengthOf(bundle[file]?.code)))
  for (const file of extraJs) {
    if (selectedJs.length >= jsLimit) break
    selectedJs.push(file)
  }

  const cssLimit = Math.max(0, maxCss)
  const selectedCss = staticCss
    .filter(file => !existingHrefs.has(file))
    .sort(bySizeDesc(file => byteLengthOf(bundle[file]?.source)))
    .slice(0, cssLimit)

  return { js: selectedJs, css: selectedCss }
}

export function preloadMainBundle(options = {}) {
  let base = './'

  return {
    name: 'hermes:preload-main-bundle',
    apply: 'build',
    configResolved(config) {
      base = config.base || './'
    },
    transformIndexHtml: {
      order: 'post',
      handler(html, ctx) {
        if (!ctx?.bundle) return html
        const existingHrefs = collectExistingAssetRefs(html, base)
        const { js, css } = selectMainPreloads(ctx.bundle, { ...options, existingHrefs })
        if (js.length === 0 && css.length === 0) return html

        return {
          html,
          tags: [
            ...js.map(file => ({
              tag: 'link',
              attrs: { rel: 'modulepreload', crossorigin: true, href: formatAssetHref(base, file) },
              injectTo: 'head'
            })),
            ...css.map(file => ({
              tag: 'link',
              attrs: { rel: 'preload', as: 'style', crossorigin: true, href: formatAssetHref(base, file) },
              injectTo: 'head'
            }))
          ]
        }
      }
    }
  }
}
