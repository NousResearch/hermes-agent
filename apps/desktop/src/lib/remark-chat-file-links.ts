import { isLocalFilesystemImageTarget, isRelativeFileLinkTarget, mediaKind, mediaMarkdownHref } from '@/lib/media'
import {
  hasAsciiControlChar,
  MAX_FILE_LINK_TARGET_LENGTH,
  previewMarkdownHref,
  stripFileLinkFragment,
  trimAsciiSpaces
} from '@/lib/preview-targets'

interface MdastNode {
  children?: MdastNode[]
  identifier?: string
  title?: null | string
  type: string
  url?: string
}

export interface RemarkChatFileLinksOptions {
  /** Rewrite workspace-relative file links (`docs/guide.md`, `./notes.txt`).
   *  Disable for transcripts rendered outside a session view (such as Bot Mode
   *  group rooms) that have no owning session `cwd`. */
  relative?: boolean
}

export function rewriteChatFileLinkUrl(rawUrl: string, options?: RemarkChatFileLinksOptions): null | string {
  if (!rawUrl || rawUrl.length > MAX_FILE_LINK_TARGET_LENGTH || hasAsciiControlChar(rawUrl)) {
    return null
  }

  const target = trimAsciiSpaces(rawUrl)

  if (!target) {
    return null
  }

  const isExplicit = isLocalFilesystemImageTarget(target)
  const allowRelative = options?.relative !== false

  if (!isExplicit && (!allowRelative || !isRelativeFileLinkTarget(target))) {
    return null
  }

  const cleanTarget = stripFileLinkFragment(target)

  return isExplicit && mediaKind(cleanTarget) !== 'file'
    ? mediaMarkdownHref(cleanTarget)
    : previewMarkdownHref(cleanTarget)
}

/**
 * Remark attacher for chat transcripts. Runs on the parsed mdast tree so
 * inline-code labels (`` [`src/app.tsx`](src/app.tsx#L10) ``), titled links,
 * nested brackets, escaped/nested parentheses, and same-document reference
 * links all route cleanly without fragile regexes over raw Markdown source.
 */
export function remarkChatFileLinks(options?: RemarkChatFileLinksOptions) {
  return (tree: MdastNode) => {
    const definitions = new Map<string, { title?: null | string; url: string }>()

    const collectDefinitions = (node: MdastNode) => {
      if (node.type === 'definition' && node.identifier && typeof node.url === 'string') {
        const key = node.identifier.toLowerCase()

        // CommonMark §4.7: when duplicate definitions exist, the first wins
        // (including an empty destination like `[doc]: <>`).
        if (!definitions.has(key)) {
          definitions.set(key, { title: node.title, url: node.url })
        }
      }

      for (const child of node.children ?? []) {
        collectDefinitions(child)
      }
    }

    collectDefinitions(tree)

    const visit = (node: MdastNode) => {
      const children = node.children

      if (!children) {
        return
      }

      for (let index = 0; index < children.length; index += 1) {
        const child = children[index]

        if (!child) {
          continue
        }

        if (child.type === 'link' && child.url) {
          const rewritten = rewriteChatFileLinkUrl(child.url, options)

          if (rewritten) {
            child.url = rewritten
          }
        } else if (child.type === 'linkReference' && child.identifier) {
          const definition = definitions.get(child.identifier.toLowerCase())
          const rewritten = definition ? rewriteChatFileLinkUrl(definition.url, options) : null

          // Convert only the linkReference (leaving the definition intact so
          // any imageReference sharing the same identifier keeps its raw url).
          if (rewritten) {
            children[index] = {
              children: child.children ?? [],
              title: definition?.title ?? null,
              type: 'link',
              url: rewritten
            }
          }
        }

        visit(children[index])
      }
    }

    visit(tree)
  }
}
