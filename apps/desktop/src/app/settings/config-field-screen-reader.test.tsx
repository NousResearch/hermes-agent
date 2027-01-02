import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

import { ConfigField } from './config-field'

beforeAll(() => {
  stubResizeObserver()
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(cleanup)

/** The row a screen reader hears while the keyboard stays in `field`; '' when the field names none that exists. */
const heard = (field: HTMLElement) =>
  window.document.getElementById(field.getAttribute('aria-activedescendant') ?? '')?.textContent ?? ''

const noop = () => {}

it('names every kind of settings field after its row, not after its placeholder', () => {
  render(
    <>
      <ConfigField onChange={noop} schema={{ type: 'string' }} schemaKey="x.plain" value="a" />
      <ConfigField onChange={noop} schema={{ type: 'number' }} schemaKey="x.count" value={3} />
      <ConfigField onChange={noop} schema={{ type: 'list' }} schemaKey="x.names" value={['a']} />
      <ConfigField onChange={noop} schema={{ type: 'text' }} schemaKey="x.notes" value="a" />
      <ConfigField enumOptions={['a', 'b']} onChange={noop} schema={{ type: 'string' }} schemaKey="x.pick" value="a" />
    </>
  )

  expect(screen.getByRole('textbox', { name: 'Plain' })).toBeTruthy()
  expect(screen.getByRole('spinbutton', { name: 'Count' })).toBeTruthy()
  expect(screen.getByRole('textbox', { name: 'Names' })).toBeTruthy()
  expect(screen.getByRole('textbox', { name: 'Notes' })).toBeTruthy()
  expect(screen.getByRole('combobox', { name: 'Pick' })).toBeTruthy()
})

it('tells the free-text picker which suggestion Enter takes', () => {
  const onChange = vi.fn()

  render(
    <ConfigField
      enumOptions={['alloy', 'ash', 'ballad']}
      onChange={onChange}
      schema={{ type: 'string' }}
      schemaKey="tts.openai.voice"
      value="alloy"
    />
  )

  const field = screen.getByRole('combobox', { name: /voice/i })
  fireEvent.focus(field)
  expect(window.document.getElementById(field.getAttribute('aria-controls')!)?.getAttribute('role')).toBe('listbox')
  expect(heard(field)).toBe('')

  fireEvent.keyDown(field, { key: 'ArrowDown' })
  fireEvent.keyDown(field, { key: 'ArrowDown' })
  expect(heard(field)).toBe('ash')
  expect(screen.getByRole('option', { checked: true }).textContent).toBe('alloy')

  fireEvent.keyDown(field, { key: 'Enter' })
  expect(onChange).toHaveBeenLastCalledWith('ash')
})

it('names the searchable picker and its highlighted row, also right after typing a filter', () => {
  render(
    <ConfigField
      enumOptions={['America/New_York', 'Asia/Kolkata', 'Europe/Berlin']}
      onChange={noop}
      schema={{ searchable: true, type: 'string' }}
      schemaKey="timezone"
      value="Europe/Berlin"
    />
  )

  fireEvent.click(screen.getByRole('combobox', { name: 'Timezone' }))
  const search = screen.getByPlaceholderText(/search/i)
  expect(screen.getAllByRole('combobox', { name: 'Timezone' })).toContain(search)
  expect(heard(search)).toBe('America/New_York')

  fireEvent.change(search, { target: { value: 'kolkata' } })
  expect(heard(search)).toBe('Asia/Kolkata')
})
