import { act, cleanup, render } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import type * as ShellVariant from '@/store/shell-variant'

import {
  bindHeaderActionsEmpty,
  HEADER_ACTIONS_EMPTY_ATTR,
  SettingsPageHeaderActions,
  SettingsPageHeaderActionsHost,
  SettingsPageHeaderSlot
} from './page-header-slot'

vi.mock('@/store/shell-variant', async importOriginal => ({
  ...(await importOriginal<typeof ShellVariant>()),
  usePortalShell: () => true
}))

afterEach(cleanup)

let setControl: (shown: boolean) => void = () => undefined

function Header({ slot = true }: { slot?: boolean }) {
  const [shown, set] = useState(false)
  setControl = set

  return (
    <div className="portal-page-header-actions">
      {slot && (
        <span className="contents" ref={bindHeaderActionsEmpty}>
          {shown ? <button type="button">Add machine</button> : null}
        </span>
      )}
    </div>
  )
}

it('marks the header actions box empty while no page has portalled a control into the slot', async () => {
  const { container, rerender } = render(<Header />)
  const actions = container.querySelector<HTMLElement>('.portal-page-header-actions')!

  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(true)

  await act(async () => setControl(true))
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(false)

  await act(async () => setControl(false))
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(true)

  rerender(<Header slot={false} />)
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(false)
})

it('counts text as content, like :empty, and ignores comments', () => {
  const { container } = render(
    <div className="portal-page-header-actions">
      <span className="contents" />
    </div>
  )

  const actions = container.querySelector<HTMLElement>('.portal-page-header-actions')!
  const slot = container.querySelector<HTMLElement>('.contents')!

  slot.append(slot.ownerDocument.createComment('portal anchor'))
  const release = bindHeaderActionsEmpty(slot)
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(true)

  release()
  slot.append('text')
  const releaseAgain = bindHeaderActionsEmpty(slot)
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(false)

  releaseAgain()
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(false)
})

it('does nothing outside a header actions box', () => {
  const { container } = render(
    <div className="something-else">
      <span className="contents" />
    </div>
  )

  const parent = container.querySelector<HTMLElement>('.something-else')!
  const release = bindHeaderActionsEmpty(container.querySelector<HTMLElement>('.contents'))

  expect(parent.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(false)
  release()
  expect(bindHeaderActionsEmpty(null)).toBeTypeOf('function')
})

let setPageControl: (shown: boolean) => void = () => undefined

function Page() {
  const [shown, set] = useState(false)
  setPageControl = set

  return shown ? (
    <SettingsPageHeaderActions>
      <button type="button">Add machine</button>
    </SettingsPageHeaderActions>
  ) : null
}

it('collapses the frame header actions until a page portals its control into the slot', async () => {
  const { container } = render(
    <SettingsPageHeaderActionsHost>
      <div className="portal-page-header-actions">
        <SettingsPageHeaderSlot />
      </div>
      <Page />
    </SettingsPageHeaderActionsHost>
  )

  const actions = container.querySelector<HTMLElement>('.portal-page-header-actions')!

  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(true)

  await act(async () => setPageControl(true))
  expect(actions.querySelector('button')?.textContent).toBe('Add machine')
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(false)

  await act(async () => setPageControl(false))
  expect(actions.hasAttribute(HEADER_ACTIONS_EMPTY_ATTR)).toBe(true)
})
