// @vitest-environment jsdom
import { render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'

import { Command, CommandInput, CommandList } from './command'

it.each(['default', 'menu'] as const)('names a %s search field and leaves spellcheck off', variant => {
  render(
    <Command variant={variant}>
      <CommandInput placeholder="Search models" />
      <CommandList />
    </Command>
  )

  expect(screen.getByRole('combobox', { name: 'Search models' }).getAttribute('spellcheck')).toBe('false')
})
