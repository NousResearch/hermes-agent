// Custom Oxlint JS plugin for apps/desktop:
// - no-portal-arbitrary: Drift guard G2 (DESIGN.md "Portal design language")
// - no-atom-mirrored-ref: Ban mirroring reactive values into refs via useEffect
// - no-inline-render: Ban calling render() callbacks inline in JSX (React #310)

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

function attributeHasTargetBlank(attr) {
  const val = attr?.value

  if (!val) {
    return false
  }

  if (val.type === 'Literal') {
    return val.value === '_blank'
  }

  if (val.type === 'JSXExpressionContainer') {
    const expr = val.expression

    if (expr?.type === 'Literal') {
      return expr.value === '_blank'
    }

    if (expr?.type === 'ConditionalExpression') {
      return (
        (expr.consequent?.type === 'Literal' && expr.consequent.value === '_blank') ||
        (expr.alternate?.type === 'Literal' && expr.alternate.value === '_blank')
      )
    }
  }

  return false
}

const noBareTargetBlank = {
  meta: {
    type: 'problem',
    messages: {
      bare: 'Do not render a bare `<a target="_blank">` without an `onClick` handler: Electron denies `setWindowOpenHandler` popups unconditionally (window-open-policy.ts). Route clicks through `handleExternalAnchorClick` or `<ExternalLink>` from `@/lib/external-link`.'
    },
    schema: []
  },
  create(context) {
    return {
      JSXOpeningElement(node) {
        if (node.name?.type !== 'JSXIdentifier' || node.name.name !== 'a') {
          return
        }

        const attrs = node.attributes ?? []
        const targetAttr = attrs.find(a => a.type === 'JSXAttribute' && a.name?.name === 'target')

        if (!attributeHasTargetBlank(targetAttr)) {
          return
        }

        const hasOnClick = attrs.some(a => a.type === 'JSXAttribute' && a.name?.name === 'onClick')

        if (!hasOnClick) {
          context.report({ node, messageId: 'bare' })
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
    'no-bare-target-blank': noBareTargetBlank
  }
}
