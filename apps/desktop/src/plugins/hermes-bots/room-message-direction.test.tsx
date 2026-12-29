import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async () => ({
  ...(await (await import('./group-test-utils')).pluginSdkMock({})),
  Button: () => null,
  useI18n: () => ({ locale: 'en', t: {} })
}))

import { RoomMessage } from './group-room-ui'

afterEach(cleanup)

const RTL_TABLE = '| עמודה | שנייה |\n| --- | --- |\n| נתון | עוד |'

function roomDir(container: HTMLElement, role: 'member' | 'user') {
  return container.querySelector(`[data-room-message="${role}"] [data-selectable-text="true"]`)?.getAttribute('dir')
}

it('resolves an RTL room message containing a markdown table to rtl', () => {
  const { container } = render(
    <RoomMessage author="alpha" text={RTL_TABLE}>
      <div data-selectable-text="true">{RTL_TABLE}</div>
    </RoomMessage>
  )

  expect(roomDir(container, 'member')).toBe('rtl')
})

it('resolves an RTL user message in the room to rtl', () => {
  const { container } = render(
    <RoomMessage author="You" isUser text="שלום עולם">
      <div data-selectable-text="true">שלום עולם</div>
    </RoomMessage>
  )

  expect(roomDir(container, 'user')).toBe('rtl')
})

it('keeps an English message ltr and a neutral-only one on auto', () => {
  const english = render(
    <RoomMessage author="alpha" text="English text">
      <div data-selectable-text="true">English text</div>
    </RoomMessage>
  )

  expect(roomDir(english.container, 'member')).toBe('ltr')

  const neutral = render(
    <RoomMessage author="alpha" text="12345">
      <div data-selectable-text="true">12345</div>
    </RoomMessage>
  )

  expect(roomDir(neutral.container, 'member')).toBe('auto')
})
