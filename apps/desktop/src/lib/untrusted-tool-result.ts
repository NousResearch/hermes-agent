/**
 * The tool's own output inside the `<untrusted_tool_result>` block the backend stores web, browser and MCP
 * results in (`agent/tool_dispatch_helpers.py::_maybe_wrap_untrusted`): the block opens with a sentence for the
 * model, then a blank line, then the output. Null when the text is not such a block.
 */
export function untrustedToolPayload(value: string): null | string {
  const trimmed = value.trim()
  const openTag = trimmed.match(/^<untrusted_tool_result\b[^>]*>\s*/)

  if (!openTag) {
    return null
  }

  const closeIndex = trimmed.lastIndexOf('</untrusted_tool_result>')

  if (closeIndex <= openTag[0].length) {
    return null
  }

  const wrapped = trimmed.slice(openTag[0].length, closeIndex).trim()
  const payloadStart = wrapped.indexOf('\n\n')

  return (payloadStart === -1 ? wrapped : wrapped.slice(payloadStart + 2)).trim()
}
