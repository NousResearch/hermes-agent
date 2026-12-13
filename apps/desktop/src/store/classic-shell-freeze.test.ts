import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { RuleTester } from 'oxlint/plugins-dev'
import ts from 'typescript'
import { describe, expect, it } from 'vitest'

type OxlintRule = Parameters<RuleTester['run']>[1]

const DESKTOP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')

// The Oxlint plugin is plain ESM without type declarations; load its rule at runtime.
const shellFreezeModule = createRequire(import.meta.url)('../../oxlint-plugins/desktop-rules.mjs') as {
  SHELL_BRANCH_MODULE: RegExp
  SHELL_BRANCH_SYMBOLS: Set<string>
  default: { rules: Record<string, OxlintRule> }
}
const { SHELL_BRANCH_MODULE, SHELL_BRANCH_SYMBOLS } = shellFreezeModule
const { files } = JSON.parse(
  fs.readFileSync(path.join(DESKTOP_ROOT, 'classic-shell-freeze-baseline.json'), 'utf8')
) as { files: string[] }

function importsShellBranch(file: string): boolean {
  const source = ts.createSourceFile(
    file,
    fs.readFileSync(path.join(DESKTOP_ROOT, file), 'utf8'),
    ts.ScriptTarget.Latest,
    true,
    file.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS
  )

  let found = false

  const visit = (node: ts.Node) => {
    if (found) {
      return
    }

    if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
      if (SHELL_BRANCH_MODULE.test(node.moduleSpecifier.text)) {
        found = true
        return
      }

      const bindings = node.importClause?.namedBindings

      if (
        bindings &&
        ts.isNamedImports(bindings) &&
        bindings.elements.some(element => SHELL_BRANCH_SYMBOLS.has((element.propertyName ?? element.name).text))
      ) {
        found = true
        return
      }
    } else if (ts.isExportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
      if (SHELL_BRANCH_MODULE.test(node.moduleSpecifier.text)) {
        found = true
        return
      }

      const clause = node.exportClause

      if (
        clause &&
        ts.isNamedExports(clause) &&
        clause.elements.some(
          element =>
            SHELL_BRANCH_SYMBOLS.has((element.propertyName ?? element.name).text) ||
            SHELL_BRANCH_SYMBOLS.has(element.name.text)
        )
      ) {
        found = true
        return
      }
    } else if (
      ts.isCallExpression(node) &&
      node.expression.kind === ts.SyntaxKind.ImportKeyword &&
      node.arguments.length === 1 &&
      ts.isStringLiteral(node.arguments[0]) &&
      SHELL_BRANCH_MODULE.test(node.arguments[0].text)
    ) {
      found = true
      return
    }

    ts.forEachChild(node, visit)
  }

  visit(source)

  return found
}

RuleTester.describe = describe
RuleTester.it = it
RuleTester.itOnly = it.only

new RuleTester().run(
  'no-new-classic-shell-branch',
  shellFreezeModule.default.rules['no-new-classic-shell-branch'],
  {
    valid: [
      {
        code: "import { usePortalShell } from '@/store/shell-variant'",
        filename: path.join(DESKTOP_ROOT, 'src/app/settings/index.tsx')
      }
    ],
    invalid: [
      {
        code: "import { usePortalShell } from '@/store/shell-variant'",
        errors: [{ messageId: 'frozen' }],
        filename: path.join(DESKTOP_ROOT, 'src/app/brand-new-shell-branch.tsx')
      },
      {
        code: "export { usePortalShell } from '@/store/shell-variant'",
        errors: [{ messageId: 'frozen' }],
        filename: path.join(DESKTOP_ROOT, 'src/app/brand-new-reexport.ts')
      },
      {
        code: "export * from '@/store/shell-policy.ts'",
        errors: [{ messageId: 'frozen' }],
        filename: path.join(DESKTOP_ROOT, 'src/app/brand-new-export-all.ts')
      },
      {
        code: "export const load = () => import('@/store/shell-variant')",
        errors: [{ messageId: 'frozen' }],
        filename: path.join(DESKTOP_ROOT, 'src/app/brand-new-dynamic.ts')
      }
    ]
  }
)

describe('classic shell freeze baseline', () => {
  it('is a clean, sorted, deduplicated list of existing production files', () => {
    expect(files.length).toBeGreaterThan(0)
    expect(files).toEqual([...files].sort())
    expect(new Set(files).size).toBe(files.length)

    for (const file of files) {
      expect(file, file).toMatch(/^src\/.+\.(ts|tsx)$/)
      expect(fs.existsSync(path.join(DESKTOP_ROOT, file)), file).toBe(true)
    }
  })

  it('keeps a file listed only while it still imports a shell branch', () => {
    for (const file of files) {
      expect(importsShellBranch(file), `${file} no longer imports a Classic/Portal shell branch`).toBe(true)
    }
  })
})
