import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'

const NAMED_LUCIDE_IMPORT_RE = /(^|[\n;])([ \t]*)import[ \t]*\{([^}]+)\}[ \t]*from[ \t]*['"]lucide-react['"][ \t]*;?/g
const BARREL_EXPORT_RE = /export\s*\{([^}]+)\}\s*from\s*'\.\/([^']+)'/g

function loadIconMap(cwd) {
  try {
    const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
    const pkgDir = path.dirname(requireFromWorkspace.resolve('lucide-react/package.json'))
    const esmDir = path.join(pkgDir, 'dist/esm')
    const barrelPath = path.join(esmDir, 'lucide-react.js')
    const barrel = fs.readFileSync(barrelPath, 'utf8')
    const map = new Map()
    for (const match of barrel.matchAll(BARREL_EXPORT_RE)) {
      const target = path.join(esmDir, match[2]).replaceAll('\\', '/')
      for (const part of match[1].split(',')) {
        const asMatch = part.trim().match(/^default\s+as\s+(\w+)$/)
        if (asMatch) map.set(asMatch[1], target)
      }
    }
    return map.size > 0 ? map : null
  } catch {
    return null
  }
}

export function rewriteLucideImports(code, iconMap) {
  if (!iconMap || !code.includes('lucide-react')) return null
  let changed = false
  const rewritten = code.replace(NAMED_LUCIDE_IMPORT_RE, (full, prefix, indent, rawSpecs) => {
    const cleaned = rawSpecs
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/\/\/[^\n]*/g, '')
    const items = cleaned.split(',').map(s => s.trim()).filter(Boolean)
    if (items.length === 0) return full

    const directStmts = []
    const typeSpecs = []
    const fallbackSpecs = []

    for (const item of items) {
      if (item.startsWith('type ')) {
        typeSpecs.push(item.slice(5).trim())
        continue
      }
      const parts = item.split(/\s+as\s+/).map(s => s.trim())
      const orig = parts[0]
      const local = parts[1] ?? orig
      const target = iconMap.get(orig)
      if (target) {
        directStmts.push(`import ${local} from ${JSON.stringify(target.replaceAll('\\', '/'))};`)
      } else {
        fallbackSpecs.push(item)
      }
    }

    if (directStmts.length === 0) return full
    changed = true
    const stmts = [...directStmts]
    if (typeSpecs.length > 0) {
      stmts.push(`import type { ${typeSpecs.join(', ')} } from 'lucide-react';`)
    }
    if (fallbackSpecs.length > 0) {
      stmts.push(`import { ${fallbackSpecs.join(', ')} } from 'lucide-react';`)
    }
    // Preserve exact line count so sourcemaps stay aligned when build.sourcemap is enabled.
    const originalNewlines = (full.slice(prefix.length).match(/\n/g) ?? []).length
    return `${prefix}${indent}${stmts.join(' ')}${'\n'.repeat(originalNewlines)}`
  })
  return changed ? rewritten : null
}

/**
 * Production build plugin that rewrites named icon imports from `lucide-react`
 * to their direct ESM icon modules, avoiding Rolldown loading all ~1,713 icon
 * files re-exported by `lucide-react/dist/esm/lucide-react.js`.
 */
export function lucideDirectImports(cwd) {
  let iconMap
  return {
    name: 'hermes:lucide-direct-imports',
    apply: 'build',
    enforce: 'pre',
    transform: {
      filter: {
        id: { exclude: [/[/\\]node_modules[/\\]/] },
        code: 'lucide-react',
      },
      handler(code) {
        if (iconMap === undefined) iconMap = loadIconMap(cwd)
        const rewritten = rewriteLucideImports(code, iconMap)
        return rewritten ? { code: rewritten, map: null } : null
      },
    },
  }
}
