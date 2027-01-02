import { act, cleanup, render } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it } from 'vitest'

import { bindChatEmptyOwner, CHAT_EMPTY_OWNED_ATTR } from './empty-host'

afterEach(cleanup)

let setOwned: (owned: boolean) => void = () => undefined

function Surface({ host = true }: { host?: boolean }) {
  const [owned, set] = useState(false)
  setOwned = set

  return (
    <div data-chat-landing="true" data-chat-surface="">
      <div data-slot="composer-dock" />
      {host && (
        <div data-chat-empty-host="" ref={bindChatEmptyOwner}>
          {owned ? <span>plugin empty state</span> : null}
        </div>
      )}
    </div>
  )
}

it('marks the chat surface while a contributor renders into the empty host, and clears it', async () => {
  const { container, rerender } = render(<Surface />)
  const surface = container.querySelector<HTMLElement>('[data-chat-surface]')!

  expect(surface.hasAttribute(CHAT_EMPTY_OWNED_ATTR)).toBe(false)

  await act(async () => setOwned(true))
  expect(surface.hasAttribute(CHAT_EMPTY_OWNED_ATTR)).toBe(true)

  await act(async () => setOwned(false))
  expect(surface.hasAttribute(CHAT_EMPTY_OWNED_ATTR)).toBe(false)

  await act(async () => setOwned(true))
  rerender(<Surface host={false} />)
  expect(surface.hasAttribute(CHAT_EMPTY_OWNED_ATTR)).toBe(false)
})

it('reads content the host already has when it mounts', () => {
  const { container } = render(
    <div data-chat-surface="">
      <div data-chat-empty-host="">text counts, like :empty</div>
    </div>
  )

  const surface = container.querySelector<HTMLElement>('[data-chat-surface]')!
  const host = container.querySelector<HTMLElement>('[data-chat-empty-host]')!

  const release = bindChatEmptyOwner(host)
  expect(surface.hasAttribute(CHAT_EMPTY_OWNED_ATTR)).toBe(true)

  release()
  expect(surface.hasAttribute(CHAT_EMPTY_OWNED_ATTR)).toBe(false)
})
