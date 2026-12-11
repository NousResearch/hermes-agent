import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'

// Icon packages whose ESM entry re-exports thousands of per-icon modules.
// Rewriting named imports to the per-icon files listed in each package's own
// barrel avoids loading ~11,000 unused modules on every build and dev start.
const BARREL_ENTRIES = {
  '@tabler/icons-react': 'dist/esm/tabler-icons-react.mjs',
  '@icons-pack/react-simple-icons': 'index.mjs',
  'lucide-react': 'dist/esm/lucide-react.js',
}

const EXPORT_RE = /export\s*\{([^}]+)\}\s*from\s*['"](\.\/[^'"]+)['"]/g
const IMPORT_RE =
  /\bimport\s+(?!type\b)\{([^}]+)\}\s*from\s*['"](@tabler\/icons-react|@icons-pack\/react-simple-icons|lucide-react)['"]\s*;?/g
const CODE_FILTER = /from\s*['"](?:@tabler\/icons-react|@icons-pack\/react-simple-icons|lucide-react)['"]/
const COMMENT_RE = /\/\*[\s\S]*?\*\/|\/\/[^\n]*/g

function parseBarrelExports(requireFromApp, pkg, entryRel) {
  let pkgJsonPath
  try {
    pkgJsonPath = requireFromApp.resolve(`${pkg}/package.json`)
  } catch {
    return null
  }
  const pkgDir = path.dirname(pkgJsonPath)
  const entryPath = path.join(pkgDir, entryRel)
  if (!fs.existsSync(entryPath)) return null
  const entryDirPosix = path.posix.dirname(entryRel)
  const text = fs.readFileSync(entryPath, 'utf8')
  const map = new Map()
  for (const match of text.matchAll(EXPORT_RE)) {
    const relTarget = path.posix.normalize(path.posix.join(entryDirPosix, match[2]))
    const specifier = `${pkg}/${relTarget}`
    for (const part of match[1].split(',')) {
      const trimmed = part.trim()
      if (!trimmed) continue
      const asMatch = trimmed.match(/^([A-Za-z_$][\w$]*)\s+as\s+([A-Za-z_$][\w$]*)$/)
      if (asMatch) map.set(asMatch[2], { imported: asMatch[1], specifier })
      else if (/^[A-Za-z_$][\w$]*$/.test(trimmed)) map.set(trimmed, { imported: trimmed, specifier })
    }
  }
  return map
}

export function rewriteIconBarrelImports(code, getExports) {
  let changed = false
  const out = code.replace(IMPORT_RE, (full, specList, pkg) => {
    const map = getExports(pkg)
    if (!map) return full
    const cleaned = specList.replace(COMMENT_RE, '')
    const lines = []
    for (const raw of cleaned.split(',')) {
      const spec = raw.trim()
      if (!spec) continue
      if (/^type\s+/.test(spec)) {
        lines.push(`import type { ${spec.replace(/^type\s+/, '')} } from ${JSON.stringify(pkg)};`)
        continue
      }
      const asMatch = spec.match(/^([A-Za-z_$][\w$]*)\s+as\s+([A-Za-z_$][\w$]*)$/)
      const exported = asMatch ? asMatch[1] : spec
      const local = asMatch ? asMatch[2] : spec
      if (!/^[A-Za-z_$][\w$]*$/.test(exported) || !/^[A-Za-z_$][\w$]*$/.test(local)) return full
      const target = map.get(exported)
      if (!target) return full
      const clause = target.imported === 'default' ? local : `{ ${target.imported} as ${local} }`
      lines.push(`import ${clause} from ${JSON.stringify(target.specifier)};`)
    }
    if (lines.length === 0) return full
    changed = true
    // Keep rewritten imports on one line and pad to the original newline count so dev
    // sourcemaps stay line-aligned and single-line comments stay commented.
    const newlines = (full.match(/\n/g) ?? []).length
    return lines.join(' ') + '\n'.repeat(newlines)
  })
  return changed ? out : null
}

/**
 * Vite plugin that rewrites named imports from large icon barrels to direct
 * per-icon module paths parsed from each installed package's ESM entry.
 *
 * @param {{ cwd: string }} options
 */
export function directIconImports({ cwd }) {
  const requireFromApp = createRequire(path.join(cwd, 'package.json'))
  const cache = new Map()
  const getExports = pkg => {
    if (!cache.has(pkg)) {
      cache.set(pkg, parseBarrelExports(requireFromApp, pkg, BARREL_ENTRIES[pkg]))
    }
    return cache.get(pkg)
  }

  return {
    name: 'hermes:direct-icon-imports',
    enforce: 'pre',
    transform: {
      filter: {
        id: { exclude: /[/\\]node_modules[/\\]/ },
        code: CODE_FILTER,
      },
      handler(code) {
        const rewritten = rewriteIconBarrelImports(code, getExports)
        return rewritten === null ? null : { code: rewritten, map: null }
      },
    },
  }
}
