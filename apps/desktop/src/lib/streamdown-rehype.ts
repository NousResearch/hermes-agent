import { type ComponentProps, createElement } from 'react'
import { defaultRehypePlugins, Streamdown as StreamdownBase } from 'streamdown'

import { hasAmbiguousRootedPrefix, normalizeUrlForPrefixCheck } from '@/lib/preview-targets'

type RehypePluginEntry = (typeof defaultRehypePlugins)[string]

interface HastNode {
  children?: HastNode[]
  properties?: Record<string, unknown>
  tagName?: string
  type: string
}

// Protocol-relative (`//host/path`), UNC/mixed-separator (`\\host`, `/\host`,
// `\/host`, `/%2f`, `/%5c`), and unrewritten dot-relative (`./route`,
// `../route`) hrefs are parsed by rehype-harden against a dummy origin and
// emitted as root-relative paths (`/path`), which the chat link renderer would
// mistake for local filesystem paths. Legitimate relative file links are
// already rewritten to `#preview/…` before rehype runs, so any remaining match
// here is demoted to inert text.
const DOT_RELATIVE_HREF_RE = /^\.\.?[/\\]/

function isAmbiguousRelativeHref(rawHref: string): boolean {
  const normalized = normalizeUrlForPrefixCheck(rawHref)

  return DOT_RELATIVE_HREF_RE.test(normalized) || hasAmbiguousRootedPrefix(normalized)
}

function demoteAmbiguousRelativeLinks(tree: HastNode): void {
  const visit = (node: HastNode) => {
    const children = node.children

    if (!children) {
      return
    }

    for (let index = 0; index < children.length; index += 1) {
      const child = children[index]

      if (!child) {
        continue
      }

      if (child.type === 'element' && child.tagName === 'a') {
        const rawHref = typeof child.properties?.href === 'string' ? child.properties.href : ''

        if (isAmbiguousRelativeHref(rawHref)) {
          children[index] = {
            children: child.children ?? [],
            properties: {},
            tagName: 'span',
            type: 'element'
          }
        }
      }

      visit(children[index])
    }
  }

  visit(tree)
}

export function rehypeBlockAmbiguousRelativeLinks() {
  return demoteAmbiguousRelativeLinks
}

// Distinct attacher function identity so unified's plugin deduplication does
// not collapse the post-harden pass into the pre-harden pass.
export function rehypeBlockPostHardenAmbiguousRelativeLinks() {
  return demoteAmbiguousRelativeLinks
}

function withTextOnlyLinkBlockPolicy(plugin: RehypePluginEntry): RehypePluginEntry {
  if (Array.isArray(plugin)) {
    const [fn, options, ...rest] = plugin
    const baseOptions = options && typeof options === 'object' ? (options as Record<string, unknown>) : {}

    return [fn, { ...baseOptions, linkBlockPolicy: 'text-only' }, ...rest] as RehypePluginEntry
  }

  return [plugin, { linkBlockPolicy: 'text-only' }] as RehypePluginEntry
}

/**
 * Streamdown's default rehype security pipeline (`raw` → `sanitize` → `harden`)
 * with `linkBlockPolicy: 'text-only'` and pre-/post-harden guards for ambiguous
 * protocol-relative / UNC / unrewritten dot-relative hrefs (the pre-harden pass
 * catches raw `//`, `./`, `../`, and encoded separators before `harden` rewrites
 * them; the post-harden pass catches dot-segment paths like `/.//evil.com/x`
 * that WHATWG URL normalization inside `harden` collapses into `//evil.com/…`).
 *
 * URL validation is unchanged — disallowed schemes (`javascript:`, `data:`,
 * `vbscript:`) and unrewritten relative hrefs are still stripped to inert
 * `<span>` elements — without appending the misleading literal `" [blocked]"`
 * suffix to ordinary conversation prose (#166225).
 *
 * Note: Streamdown only merges its `allowedTags` prop into the sanitize schema
 * when `rehypePlugins` keeps the default array identity; callers needing
 * `allowedTags` must pass their own rehype pipeline instead of this constant.
 */
export const DESKTOP_REHYPE_PLUGINS: RehypePluginEntry[] = Object.entries(defaultRehypePlugins).flatMap(
  ([key, plugin]) =>
    key === 'harden'
      ? [
          rehypeBlockAmbiguousRelativeLinks as RehypePluginEntry,
          withTextOnlyLinkBlockPolicy(plugin),
          rehypeBlockPostHardenAmbiguousRelativeLinks as RehypePluginEntry
        ]
      : [plugin]
)

/**
 * Desktop-configured Streamdown wrapper for plugin SDK consumers: applies
 * `DESKTOP_REHYPE_PLUGINS` by default unless the caller supplies custom
 * `rehypePlugins` or `allowedTags`.
 */
export function DesktopStreamdown({ rehypePlugins, ...props }: ComponentProps<typeof StreamdownBase>) {
  const effectiveRehypePlugins = rehypePlugins ?? (props.allowedTags ? undefined : DESKTOP_REHYPE_PLUGINS)

  return createElement(StreamdownBase, {
    ...props,
    ...(effectiveRehypePlugins !== undefined ? { rehypePlugins: effectiveRehypePlugins } : {})
  })
}
