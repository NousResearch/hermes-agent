import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { $readAloudUnheard, setReadAloudUnheard } from '@/store/read-aloud-unheard'

import { ReadAloudSettings } from './read-aloud-settings'

afterEach(() => {
  cleanup()
  setReadAloudUnheard(false)
})

it('keeps unheard replies silent until the switch is turned on, and remembers it', () => {
  render(<ReadAloudSettings activeSectionId="voice" />)
  const toggle = screen.getByRole('switch', { name: 'Read unheard replies when a chat opens' })

  expect(toggle.getAttribute('aria-checked')).toBe('false')
  fireEvent.click(toggle)
  expect($readAloudUnheard.get()).toBe(true)
  expect(localStorage.getItem('hermes.desktop.readAloudUnheard')).toBe('true')
})

it('shows only on the speech page of the Voice section', () => {
  render(<ReadAloudSettings activeSectionId="chat" />)
  expect(screen.queryByRole('switch')).toBeNull()
})
