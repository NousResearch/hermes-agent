// Custom Oxlint JS plugin for apps/desktop:
// - no-portal-arbitrary: Drift guard G2 (DESIGN.md "Portal design language")
// - no-atom-mirrored-ref: Ban mirroring reactive values into refs via useEffect
// - no-inline-render: Ban calling render() callbacks inline in JSX (React #310)
// - no-new-classic-shell-branch: Freeze the Classic/Portal shell bifurcation

import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const realpathOrResolve = file => {
  const resolved = path.resolve(file)

  try {
    return fs.realpathSync.native(resolved)
  } catch {
    return resolved
  }
}

const DESKTOP_ROOT = realpathOrResolve(fileURLToPath(new URL('..', import.meta.url)))

/** Modules and symbols that make a file take part in the Classic vs Portal shell choice. */
export const SHELL_BRANCH_MODULE = /(?:^|\/)(shell-policy|shell-presentation|shell-variant)(?:\.[cm]?[jt]sx?)?$/

export const SHELL_BRANCH_SYMBOLS = new Set([
  '$portalPreferred',
  '$portalShell',
  '$shellChoice',
  '$shellForced',
  'PORTAL_SHELL_RELEASE_ENABLED',
  'rendersPortalShell',
  'setPortalPreferred',
  'usePortalShell'
])

// The stores that DEFINE the branches. Everything else that reads them is frozen
// to the baseline list so Classic can shrink without new readers appearing.
const DEFINING_SHELL_STORES = new Set([
  'src/store/shell-policy.ts',
  'src/store/shell-presentation.ts',
  'src/store/shell-variant.ts'
])

const frozenBaseline = new Set(
  JSON.parse(fs.readFileSync(new URL('../classic-shell-freeze-baseline.json', import.meta.url), 'utf8')).files
)

const relativeToDesktop = filename =>
  path.relative(DESKTOP_ROOT, realpathOrResolve(filename)).split(path.sep).join('/')

function referencesShellBranchModule(sourceNode) {
  return typeof sourceNode?.value === 'string' && SHELL_BRANCH_MODULE.test(sourceNode.value)
}

function importsShellBranch(node) {
  if (referencesShellBranchModule(node.source)) {
    return true
  }

  return (node.specifiers ?? []).some(specifier => {
    if (specifier.type === 'ImportSpecifier') {
      const name = specifier.imported?.name ?? specifier.imported?.value
      return SHELL_BRANCH_SYMBOLS.has(name)
    }

    if (specifier.type === 'ExportSpecifier') {
      const local = specifier.local?.name ?? specifier.local?.value
      const exported = specifier.exported?.name ?? specifier.exported?.value
      return SHELL_BRANCH_SYMBOLS.has(local) || SHELL_BRANCH_SYMBOLS.has(exported)
    }

    return false
  })
}

const noNewClassicShellBranch = {
  meta: {
    type: 'problem',
    messages: {
      frozen:
        'New Classic vs Portal shell branches are frozen. Build for the single Portal shell; do not add new files to classic-shell-freeze-baseline.json.'
    },
    schema: []
  },
  create(context) {
    const file = relativeToDesktop(context.filename)

    if (DEFINING_SHELL_STORES.has(file) || frozenBaseline.has(file)) {
      return {}
    }

    const checkModuleNode = node => {
      if (importsShellBranch(node)) {
        context.report({ node, messageId: 'frozen' })
      }
    }

    return {
      ImportDeclaration: checkModuleNode,
      ExportNamedDeclaration(node) {
        if (node.source) {
          checkModuleNode(node)
        }
      },
      ExportAllDeclaration: checkModuleNode,
      ImportExpression(node) {
        if (referencesShellBranchModule(node.source)) {
          context.report({ node, messageId: 'frozen' })
        }
      }
    }
  }
}

const VISUAL_ARBITRARY =
  /^-?(text|leading|tracking|rounded(-[a-z]{1,2})?|bg|border(-[a-z]{1,2})?|ring|shadow|fill|stroke|outline|decoration)-\[(.+)\]$/
const TOKEN_READ = /^(?:[a-z-]+:)?var\(--[\w-]+(?:,[^\]]*)?\)$/
const SCALED = /^(rounded(-[a-z]{1,2})?-(xs|sm|md|lg|xl|2xl|3xl)|text-(xs|sm|base|lg))$/
const CLASS_CALLS = new Set(['cn', 'clsx', 'cva', 'twMerge'])

const utilityOf = token => {
  let depth = 0
  let cut = 0

  for (let i = 0; i < token.length; i++) {
    const ch = token[i]
    depth += ch === '[' ? 1 : ch === ']' ? -1 : 0

    if (ch === ':' && depth === 0) {
      cut = i + 1
    }
  }

  return token.slice(cut).replace(/^!/, '')
}

const offendingClass = token => {
  const utility = utilityOf(token)
  const arbitrary = VISUAL_ARBITRARY.exec(utility)

  if (arbitrary) {
    return !TOKEN_READ.test(arbitrary[4])
  }

  return SCALED.test(utility) || /#[0-9a-f]{3,8}\b/i.test(utility)
}

const inClassContext = ancestors =>
  ancestors.some(
    node =>
      (node.type === 'JSXAttribute' && ['className', 'class'].includes(node.name?.name)) ||
      (node.type === 'CallExpression' && CLASS_CALLS.has(node.callee?.name))
  )

const noPortalArbitrary = {
  meta: {
    type: 'suggestion',
    messages: {
      arbitrary:
        '`{{cls}}` restates a design value in redesign-only markup. Use a token-backed class or a CSS rule that reads src/app/redesign/tokens/ (DESIGN.md "Portal design language").'
    },
    schema: []
  },
  create(context) {
    const check = (node, text) => {
      if (!inClassContext(context.sourceCode.getAncestors(node))) {
        return
      }

      for (const cls of text.split(/\s+/).filter(Boolean)) {
        if (offendingClass(cls)) {
          context.report({ node, messageId: 'arbitrary', data: { cls } })
        }
      }
    }

    return {
      Literal: node => Object.prototype.toString.call(node.value) === '[object String]' && check(node, node.value),
      TemplateElement: node => check(node, node.value.cooked ?? '')
    }
  }
}

function isAstNode(value) {
  return Boolean(value && Object.prototype.toString.call(value) === '[object Object]' && value.type)
}

function isCurrentAssignment(node) {
  return (
    node.type === 'AssignmentExpression' &&
    node.left?.type === 'MemberExpression' &&
    node.left.property?.name === 'current'
  )
}

function childAstNodes(node) {
  const children = []

  for (const key of Object.keys(node)) {
    if (key === 'parent') {
      continue
    }

    const value = node[key]

    if (Array.isArray(value)) {
      for (const item of value) {
        if (isAstNode(item)) {
          children.push(item)
        }
      }
    } else if (isAstNode(value)) {
      children.push(value)
    }
  }

  return children
}

function scanEffectBody(node, reportNode, context) {
  if (!isAstNode(node)) {
    return false
  }

  if (isCurrentAssignment(node)) {
    context.report({ node: reportNode, messageId: 'mirror' })

    return true
  }

  if (node.type === 'CallExpression' && node.callee?.name === 'setMutableRef') {
    context.report({ node: reportNode, messageId: 'setMutable' })

    return true
  }

  return childAstNodes(node).some(child => scanEffectBody(child, reportNode, context))
}

const noAtomMirroredRef = {
  meta: {
    type: 'problem',
    messages: {
      mirror:
        'Do not mirror reactive values into refs via useEffect. Read $atom.get() directly in callbacks instead — refs synced from atoms lag one render and cause stale-read bugs.',
      setMutable:
        'Do not mirror reactive values into refs via useEffect (setMutableRef included). Read $atom.get() directly in callbacks instead — refs synced from atoms lag one render and cause stale-read bugs.'
    },
    schema: []
  },
  create(context) {
    return {
      CallExpression(node) {
        if (node.callee?.name !== 'useEffect') {
          return
        }

        const fn = node.arguments?.[0]

        if (!fn || fn.type !== 'ArrowFunctionExpression') {
          return
        }

        const body = fn.body

        if (!body) {
          return
        }

        if (
          body.type === 'AssignmentExpression' &&
          body.left?.type === 'MemberExpression' &&
          body.left.property?.name === 'current'
        ) {
          context.report({ node: fn, messageId: 'mirror' })
        } else if (body.type === 'BlockStatement') {
          scanEffectBody(body, fn, context)
        }
      }
    }
  }
}

const noInlineRender = {
  meta: {
    type: 'problem',
    messages: {
      inline:
        'Do not call render() callbacks inline in JSX — the callback\u2019s hooks become the host\u2019s and plugin load/replace changes the host hook count (React #310). Mount it as a component: <ContribRender render={...} /> from @/contrib/react/boundary.'
    },
    schema: []
  },
  create(context) {
    let jsxDepth = 0

    return {
      JSXExpressionContainer() {
        jsxDepth++
      },
      'JSXExpressionContainer:exit'() {
        jsxDepth--
      },
      CallExpression(node) {
        if (
          jsxDepth > 0 &&
          node.callee?.type === 'MemberExpression' &&
          node.callee.property?.name === 'render'
        ) {
          context.report({ node, messageId: 'inline' })
        }
      }
    }
  }
}

export default {
  meta: { name: 'hermes-desktop' },
  rules: {
    'no-portal-arbitrary': noPortalArbitrary,
    'no-atom-mirrored-ref': noAtomMirroredRef,
    'no-inline-render': noInlineRender,
    'no-new-classic-shell-branch': noNewClassicShellBranch
  }
}
