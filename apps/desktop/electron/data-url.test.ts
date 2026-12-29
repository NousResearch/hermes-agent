import assert from 'node:assert/strict'

import { test } from 'vitest'

import { parseDataUrl } from './data-url'

test('parseDataUrl decodes a data URL that carries parameters before the comma', () => {
  // The exact shape a rendered Mermaid diagram uses as its <img> source.
  const svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>one → two</text></svg>'
  const diagram = parseDataUrl(`data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`)

  assert.equal(diagram.mimeType, 'image/svg+xml')
  assert.equal(diagram.buffer.toString('utf8'), svg)

  const png = parseDataUrl('data:image/png;name=shot.png;base64,iVBORw0KGgo=')

  assert.equal(png.mimeType, 'image/png')
  assert.deepEqual([...png.buffer], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
})

test('parseDataUrl keeps the plain forms and refuses a URL with no payload separator', () => {
  assert.equal(parseDataUrl('data:image/png;base64,iVBORw0KGgo=').buffer.length, 8)
  assert.equal(parseDataUrl('data:,hello%20world').mimeType, 'application/octet-stream')
  assert.throws(() => parseDataUrl('data:image/png;base64'))
})
