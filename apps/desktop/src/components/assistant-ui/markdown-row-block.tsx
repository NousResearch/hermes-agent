import type { Element, Root } from 'hast'
import { memo, useMemo } from 'react'
import { Block, type BlockProps } from 'streamdown'

import { markdownRows } from '@/lib/markdown-rows'

// Keep Streamdown's normal parser, sanitizer and component overrides. Only
// unwrap the sanitized rows so the whole block shares one list or table.
function child(parent: Pick<Root, 'children'>, tag: string) {
  return parent.children.find((node): node is Element => node.type === 'element' && node.tagName === tag)
}

function rehypeRows() {
  return (tree: Root) => {
    const table = child(tree, 'table')

    if (table) {
      const body = child(table, 'tbody')

      tree.children = body ? body.children : table.children
    } else {
      const list = child(tree, 'ul') ?? child(tree, 'ol')

      if (list) {
        // Each list starts and ends with a newline. Keep one per join.
        tree.children = list.children[0]?.type === 'text' ? list.children.slice(1) : list.children
      }
    }
  }
}

export const MarkdownRowBlock = memo(function MarkdownRowBlock(props: BlockProps) {
  const rows = useMemo(() => markdownRows(props.content), [props.content])
  const plugins = useMemo(() => [...(props.rehypePlugins ?? []), rehypeRows], [props.rehypePlugins])

  if (!rows) {
    return <Block {...props} />
  }

  const { groups, header, tag } = rows
  // Repeat the delimiter in the parser input to preserve column alignment.
  // Only the header-only block below emits a thead.
  const blocks = groups.map((group, index) => (
    <Block {...props} content={header + group} key={index} rehypePlugins={plugins} />
  ))

  if (tag !== 'table') {
    const List = props.components?.[tag] ?? tag

    return (
      <List start={rows.start}>
        {'\n'}
        {blocks}
      </List>
    )
  }

  const Table = props.components?.table ?? 'table'
  const Body = props.components?.tbody ?? 'tbody'

  return (
    <Table>
      <Block {...props} content={header} rehypePlugins={plugins} />
      <Body>{blocks}</Body>
    </Table>
  )
})
