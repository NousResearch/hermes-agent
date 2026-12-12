interface CodeNode {
  children?: CodeNode[]
  data?: { hChildren?: { type: 'text'; value: string }[] }
  position?: { start: { offset?: number }; end: { offset?: number } }
  type: string
  value?: string
}

/** mdast drops the last body line ending and mdast-util-to-hast supplies LF.
 * Keep the actual CRLF before a closing fence, including in a mixed-EOL file. */
export function remarkFenceLineEnding() {
  return (tree: CodeNode, file: { value: unknown }) => {
    const source = String(file.value)
    if (!source.includes('\r\n')) {
      return
    }
    const visit = (node: CodeNode) => {
      const start = node.position?.start.offset
      const end = node.position?.end.offset
      if (node.type === 'code' && start !== undefined && end !== undefined && node.value) {
        const listing = source.slice(start, end)
        const open = /^(`{3,}|~{3,})/.exec(listing)?.[1]
        const close = /\r\n[ \t>]*(`{3,}|~{3,})[ \t]*$/.exec(listing)?.[1]
        if (open && close?.startsWith(open)) {
          node.data = { ...node.data, hChildren: [{ type: 'text', value: `${node.value}\r\n` }] }
        }
      }
      node.children?.forEach(visit)
    }
    visit(tree)
  }
}
