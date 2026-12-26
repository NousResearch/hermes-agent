import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { AUTO_LEARNING_KEY, AutoLearningField } from './auto-learning-field'
import { getNested, sectionFieldEntries, setNested } from './helpers'

const schema = { options: ['low', 'medium', 'high'], type: 'select' as const }

interface FieldState {
  enabled?: unknown
  locale?: 'en' | 'ru'
}

function renderField(level: unknown, { enabled, locale = 'en' }: FieldState = {}) {
  const onChange = vi.fn()

  const view = render(
    <I18nProvider configClient={null} initialLocale={locale}>
      <AutoLearningField
        config={{ auxiliary: { background_review: { enabled, level } } }}
        onChange={onChange}
        schema={schema}
        schemaKey={AUTO_LEARNING_KEY}
        value={level}
      />
    </I18nProvider>
  )

  return { onChange, view }
}

const openList = () => fireEvent.keyDown(screen.getByRole('combobox'), { key: 'ArrowDown' })

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
})
afterEach(cleanup)

it('offers exactly the three levels, each with what it saves, and reports the pick', async () => {
  const { onChange } = renderField('high')
  openList()
  const options = await screen.findAllByRole('option')
  expect(options.map(option => option.textContent)).toEqual([
    'Lowonly your corrections',
    'Mediumproven, reusable lessons',
    'Highmost chats'
  ])
  fireEvent.keyDown(options[0], { key: 'Enter' })
  expect(onChange).toHaveBeenCalledWith('low')
})

it('describes the chosen level', () => {
  const texts = ['low', 'medium', 'high'].map(level => {
    const { view } = renderField(level)
    const text = view.container.textContent
    cleanup()

    return text
  })

  expect(new Set(texts).size).toBe(3)
})

// The same spellings `is_truthy_value` (utils/env.py) reads as off.
it.each([false, 'false', 'off', 0])('says the level has no effect while reviews are disabled (%s)', enabled => {
  const { view } = renderField('low', { enabled })
  expect(view.container.textContent).toContain('turned off in the config')
})

it.each([undefined, null, true, 'on'])('describes the level while reviews are enabled (%s)', enabled => {
  const { view } = renderField('low', { enabled })
  expect(view.container.textContent).toContain('only your corrections')
})

it('shows High for a value the backend does not know, as the backend treats it', () => {
  renderField('lots')
  expect(screen.getByRole('combobox').textContent).toBe('High')
})

it('is translated', () => {
  const { view } = renderField('medium', { locale: 'ru' })
  expect(view.container.textContent).toContain('Автообучение')
  expect(screen.getByRole('combobox').textContent).toBe('Средне')
})

it('is a Memory row only when the backend knows the setting', () => {
  const memoryKeys = (known: boolean) =>
    sectionFieldEntries(known ? { [AUTO_LEARNING_KEY]: schema } : {}, {})
      .get('memory')!
      .map(([key]) => key)

  expect(memoryKeys(true)).toContain(AUTO_LEARNING_KEY)
  expect(memoryKeys(false)).not.toContain(AUTO_LEARNING_KEY)
  expect(getNested(setNested({}, AUTO_LEARNING_KEY, 'low'), AUTO_LEARNING_KEY)).toBe('low')
})
