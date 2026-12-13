// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { type BusyInputMode } from '@/store/busy-input-mode'
import { mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $shellChoice } from '@/store/shell-variant'

import type { ChatBarProps } from './types'

import { ChatBar } from './index'

const policy = vi.hoisted(() => vi.fn<() => BusyInputMode | null>())
vi.mock('@/app/session/hooks/use-busy-input-mode', () => ({ useBusyInputMode: policy }))

const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
const onSteer = vi.fn<NonNullable<ChatBarProps['onSteer']>>(async () => true)

function Harness(props: Partial<ChatBarProps>) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: true,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy
            disabled={false}
            gateway={null}
            onCancel={vi.fn()}
            onSteer={onSteer}
            onSubmit={onSubmit}
            sessionId="follow-up"
            state={{
              model: { canSwitch: false, model: '', provider: '' },
              tools: { enabled: false, label: '' },
              voice: { enabled: false, active: false }
            }}
            {...props}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function type(text: string) {
  const editor = screen.getByRole('textbox')
  editor.textContent = text
  fireEvent.input(editor)
}

const strip = () => screen.getByRole('group', { name: 'Follow-up actions' })
const action = (name: string) => within(strip()).getByRole<HTMLButtonElement>('button', { name })

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  $queuedPromptsBySession.set({})
  $shellChoice.set(null)
  localStorage.clear()
  vi.clearAllMocks()
})

describe.each([false, true])('busy follow-ups (portal: %s)', portal => {
  it('keeps choices visible while empty and sends through the explicit route, not the default', async () => {
    $shellChoice.set(portal)
    policy.mockReturnValue('interrupt')
    const view = render(<Harness />)
    expect(within(strip()).getAllByRole('button').map(button => button.hasAttribute('disabled'))).toEqual([true, true, true, true])
    expect(action('Redirect').getAttribute('aria-current')).toBe('true')
    expect(strip().textContent).not.toContain('↵')
    type('keep the tests')
    await waitFor(() => expect(action('Redirect').textContent).toContain('↵'))
    expect(action('Queue').textContent).toContain('↵')
    fireEvent.click(action('Steer'))
    await waitFor(() => expect(onSteer).toHaveBeenCalledWith('keep the tests', 'steer'))
    type('what changed?')
    await waitFor(() => expect(action('Ask aside').disabled).toBe(false))
    fireEvent.click(action('Ask aside'))
    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('/btw what changed?', expect.anything()))
    policy.mockReturnValue('steer')
    type('start over')
    await waitFor(() => expect(action('Steer').textContent).toContain('↵'))
    fireEvent.click(action('Redirect'))
    await waitFor(() => expect(onSteer).toHaveBeenCalledWith('start over', 'interrupt'))
    type('later')
    await waitFor(() => expect(action('Queue').disabled).toBe(false))
    fireEvent.click(action('Queue'))
    expect($queuedPromptsBySession.get()['follow-up']?.[0]?.text).toBe('later')
    view.rerender(<Harness busy={false} />)
    expect(screen.queryByRole('group', { name: 'Follow-up actions' })).toBeNull()
  })
})

it('does not promise Enter before policy loads or for disabled or slash drafts', async () => {
  policy.mockReturnValue(null)
  const view = render(<Harness />)
  type('test')
  await waitFor(() => expect(action('Queue').disabled).toBe(false))
  expect(strip().querySelector('[aria-current]')).toBeNull()
  policy.mockReturnValue('queue')
  view.rerender(<Harness disabled />)
  expect(action('Queue').disabled).toBe(true)
  expect(strip().textContent).not.toContain('↵')
  view.rerender(<Harness />)
  expect(action('Queue').getAttribute('aria-current')).toBe('true')
  type('/help')
  await waitFor(() => expect(action('Queue').disabled).toBe(true))
  expect(strip().textContent).not.toContain('↵')
  expect(action('Ask aside').disabled).toBe(true)
})
