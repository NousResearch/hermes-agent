import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'

// Icon packages whose ESM entry re-exports thousands of per-icon modules.
// Rewriting named imports to the per-icon package subpaths listed in each
// package's own barrel avoids loading ~11,000 unused modules on builds and dev starts.
const BARREL_ENTRIES = {
  '@tabler/icons-react': 'dist/esm/tabler-icons-react.mjs',
  '@icons-pack/react-simple-icons': 'index.mjs',
  'lucide-react': 'dist/esm/lucide-react.js',
}

const EXPORT_RE = /export\s*\{([^}]+)\}\s*from\s*['"](\.\/[^'"]+)['"]/g
// Anchor to start-of-line or statement terminator so commented-out imports are never rewritten.
const IMPORT_RE =
  /(^|[\n;])([ \t]*)import[ \t]*\{([^}]+)\}[ \t]*from[ \t]*['"](@tabler\/icons-react|@icons-pack\/react-simple-icons|lucide-react)['"][ \t]*;?/g
const CODE_FILTER = /from\s*['"](?:@tabler\/icons-react|@icons-pack\/react-simple-icons|lucide-react)['"]/
const COMMENT_RE = /\/\*[\s\S]*?\*\/|\/\/[^\n]*/g
const IDENT_RE = /^[A-Za-z_$][\w$]*$/

function parseBarrelExports(requireFromWorkspace, pkg, entryRel) {
  let pkgJsonPath
  try {
    pkgJsonPath = requireFromWorkspace.resolve(`${pkg}/package.json`)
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
      else if (IDENT_RE.test(trimmed)) map.set(trimmed, { imported: trimmed, specifier })
    }
  }
  return map.size > 0 ? map : null
}

export function rewriteIconBarrelImports(code, getExports) {
  let changed = false
  const out = code.replace(IMPORT_RE, (full, prefix, indent, specList, pkg) => {
    const map = getExports(pkg)
    if (!map) return full
    const cleaned = specList.replace(COMMENT_RE, '')
    const directStmts = []
    const typeSpecs = []
    const fallbackSpecs = []

    for (const raw of cleaned.split(',')) {
      const spec = raw.trim()
      if (!spec) continue
      if (/^type\s+/.test(spec)) {
        typeSpecs.push(spec.replace(/^type\s+/, '').trim())
        continue
      }
      const asMatch = spec.match(/^([A-Za-z_$][\w$]*)\s+as\s+([A-Za-z_$][\w$]*)$/)
      const exported = asMatch ? asMatch[1] : spec
      const local = asMatch ? asMatch[2] : spec
      if (!IDENT_RE.test(exported) || !IDENT_RE.test(local)) return full
      const target = map.get(exported)
      if (!target) {
        fallbackSpecs.push(spec)
        continue
      }
      const clause = target.imported === 'default' ? local : `{ ${target.imported} as ${local} }`
      directStmts.push(`import ${clause} from ${JSON.stringify(target.specifier)};`)
    }
    if (directStmts.length === 0) return full
    changed = true
    const stmts = [...directStmts]
    if (typeSpecs.length > 0) {
      stmts.push(`import type { ${typeSpecs.join(', ')} } from ${JSON.stringify(pkg)};`)
    }
    if (fallbackSpecs.length > 0) {
      stmts.push(`import { ${fallbackSpecs.join(', ')} } from ${JSON.stringify(pkg)};`)
    }
    // Keep rewritten imports on one line and pad to the original newline count so
    // sourcemaps stay line-aligned.
    const newlines = (full.slice(prefix.length).match(/\n/g) ?? []).length
    return `${prefix}${indent}${stmts.join(' ')}${'\n'.repeat(newlines)}`
  })
  return changed ? out : null
}

/**
 * Production build Vite plugin that rewrites named imports from large icon barrels to
 * direct per-icon module subpaths parsed lazily from each installed package's ESM entry.
 * Scoped to `apply: 'build'` so Vite dev server's dependency pre-bundler does not
 * re-optimize deep icon subpaths on demand mid-session.
 *
 * @param {{ cwd: string }} options
 */
export function directIconImports({ cwd }) {
  const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
  const cache = new Map()
  const getExports = pkg => {
    if (!cache.has(pkg)) {
      cache.set(pkg, parseBarrelExports(requireFromWorkspace, pkg, BARREL_ENTRIES[pkg]))
    }
    return cache.get(pkg)
  }

  return {
    name: 'hermes:direct-icon-imports',
    apply: 'build',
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
