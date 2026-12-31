import { stripAnsi } from '@hermes/shared/ansi'
import { parseCommandDispatch } from '@hermes/shared/slash'
import { expect, it } from 'vitest'

import { chatMarkupToAnsi, slashReplyText } from '../lib/chatMarkup.js'

const bold = (text: string) => `\x1b[1m${text}\x1b[22m`

it('draws the marks a messaging reply uses instead of printing them', () => {
  expect(chatMarkupToAnsi('**Sessions:** 2 | **Tool calls:** 4')).toBe(`${bold('Sessions:')} 2 | ${bold('Tool calls:')} 4`)
  expect(stripAnsi(chatMarkupToAnsi('Busy mode set to **`queue`**.\n_(takes effect on next message)_'))).toBe(
    'Busy mode set to queue.\n(takes effect on next message)'
  )
})

it('keeps the text a command quotes exactly', () => {
  for (const plain of ['my_skill_name and __init__.py', '2 ** 3 ** 4', 'a * b * c', '$4.20 of $10']) {
    expect(chatMarkupToAnsi(plain)).toBe(plain)
  }

  expect(chatMarkupToAnsi('run `ls **/*.py _x_`')).toBe('run ls **/*.py _x_')
  expect(chatMarkupToAnsi('Last output:\n```\nx = 2 ** n ** `m`\n```')).toBe('Last output:\nx = 2 ** n ** `m`')
})

it('touches only output the gateway marked as chat Markdown', () => {
  const output = '**kept**'

  expect(slashReplyText(parseCommandDispatch({ output, type: 'exec' }) as any)).toBe(output)
  expect(slashReplyText(parseCommandDispatch({ markdown: true, output, type: 'exec' }) as any)).toBe(bold('kept'))
  expect(slashReplyText({ markdown: true })).toBeUndefined()
})
