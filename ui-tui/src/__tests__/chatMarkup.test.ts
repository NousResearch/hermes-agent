import { stripAnsi } from '@hermes/shared/ansi'
import { parseCommandDispatch } from '@hermes/shared/slash'
import { expect, it } from 'vitest'

import { chatMarkupToAnsi, slashReplyText } from '../lib/chatMarkup.js'

const bold = (text: string) => `\x1b[1m${text}\x1b[22m`

it('draws the marks of a reply the gateway marked as chat Markdown, and touches no other output', () => {
  const reply = (output: string, markdown?: boolean) =>
    slashReplyText(parseCommandDispatch({ output, type: 'exec', ...(markdown && { markdown }) }) as any)

  const marked = '**Sessions:** 2 | **Tool calls:** 4'

  expect(reply(marked, true)).toBe(`${bold('Sessions:')} 2 | ${bold('Tool calls:')} 4`)
  expect(reply(marked)).toBe(marked)
  expect(stripAnsi(reply('Busy mode set to **`queue`**.\n_(takes effect on next message)_', true)!)).toBe(
    'Busy mode set to queue.\n(takes effect on next message)'
  )
  expect(slashReplyText({ markdown: true })).toBeUndefined()
})

it('keeps the text a command quotes exactly', () => {
  for (const plain of ['my_skill_name and __init__.py', '2 ** 3 ** 4', 'a * b * c', '$4.20 of $10']) {
    expect(chatMarkupToAnsi(plain)).toBe(plain)
  }

  expect(chatMarkupToAnsi('run `ls **/*.py _x_`')).toBe('run ls **/*.py _x_')
  expect(chatMarkupToAnsi('Last output:\n```\nx = 2 ** n ** `m`\n```')).toBe('Last output:\nx = 2 ** n ** `m`')
})
