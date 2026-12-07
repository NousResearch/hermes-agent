import { obsidianNoteUrl } from '@hermes/shared'

interface LinkNode {
  type: string
  url?: string
  children?: LinkNode[]
}

const NOTE_LINK_PREFIX = '#obsidian-note:'

export function obsidianNoteFromMarkdownHref(href: string | undefined): string | null {
  return href?.startsWith(NOTE_LINK_PREFIX) ? obsidianNoteUrl(href.slice(NOTE_LINK_PREFIX.length)) : null
}

/** Keep app navigation out of Markdown's external URL allowlist. Only the
 * transcript link component can turn this inert fragment into a click action. */
export function remarkObsidianNoteLinks() {
  return (tree: LinkNode) => {
    const visit = (node: LinkNode) => {
      if (node.type === 'link' && node.url) {
        const noteUrl = obsidianNoteUrl(node.url)

        if (noteUrl) {
          node.url = NOTE_LINK_PREFIX + noteUrl
        }
      }

      node.children?.forEach(visit)
    }

    visit(tree)
  }
}
