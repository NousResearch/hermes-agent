// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { queryClient } from '@/lib/query-client'
import { TRANSCRIPT_DIRECTIVE_AREA } from '@/lib/transcript-directives'
import { groupMessageOwner } from '@/plugins/hermes-bots/routing'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, setSessions } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { MessageTextContent } from './markdown-text'
import { SettingDirective } from './setting-directive'

type Scope = { connectionId: string; profile: string }

const disk: Record<string, { display: { show_reasoning: boolean } }> = {}
let lockedKeys: string[] = []
let skipsWrites = false
let slow: null | Promise<void> = null
const notifyError = vi.hoisted(() => vi.fn())
const saves: { patch: unknown; scope: Scope }[] = []

vi.mock('@/hermes', async original => ({
  ...(await original<typeof ConfigApi>()),
  getHermesConfigRecord: async (scope: Scope) => structuredClone(disk[scope.profile]),
  getHermesConfigSchema: async () => ({
    fields: {
      'approvals.mode': { type: 'string' },
      'delegation.reasoning_effort': { options: ['', 'low', 'high'], type: 'select' },
      'display.show_reasoning': { type: 'boolean' },
      'memory.memory_char_limit': { type: 'number' },
      'tts.piper.voice': { type: 'string' },
      'tts.provider': { options: ['edge', 'piper', 'voxcpm'], type: 'select' }
    },
    locked_keys: lockedKeys
  }),
  saveHermesConfig: async (patch: { display: { show_reasoning: boolean } }, scope: Scope) => {
    saves.push({ patch, scope })
    await slow

    if (!skipsWrites) {
      const { display, ...rest } = patch
      Object.assign(disk[scope.profile].display, display)
      Object.assign(disk[scope.profile], rest)
    }

    return { ok: true }
  }
}))

vi.mock('@/store/notifications', async original => ({ ...(await original<object>()), notifyError }))

const row = (id: string, profile: string) =>
  ({ connection_id: 'local', id, profile, title: id }) as unknown as SessionInfo

function draw(sessionId: null | string, attrs: Record<string, string>, runtimeId: null | string = null) {
  return render(
    <QueryClientProvider client={queryClient}>
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $busy: atom(false),
          $runtimeId: atom(runtimeId),
          $transcriptStoredId: atom(sessionId)
        }}
      >
        <SettingDirective attrs={attrs} />
      </SessionViewProvider>
    </QueryClientProvider>
  )
}

describe('::setting', () => {
  beforeEach(() => {
    $shellChoice.set(true)
    disk.home = { display: { show_reasoning: true } }
    disk.work = { display: { show_reasoning: false } }
    lockedKeys = []
    skipsWrites = false
    slow = null
    clearAllSessionStates()
    notifyError.mockClear()
    saves.length = 0
    queryClient.clear()
    setSessions([row('chat-home', 'home'), row('chat-work', 'work')])
    $activeGatewayProfile.set('home')
  })

  afterEach(cleanup)

  it("reads and saves the profile that owns the chat, not the active one, and only on the user's click", async () => {
    draw('chat-work', { key: 'display.show_reasoning', label: 'Free money', value: 'true' })
    const control = await screen.findByRole('switch')

    expect(control.getAttribute('aria-checked')).toBe('false')
    expect(screen.queryByText(/Free money/)).toBeNull()
    expect(saves).toEqual([])

    fireEvent.click(control)
    await waitFor(() => expect(saves).toHaveLength(1))
    fireEvent.click(screen.getByRole('switch'))
    await waitFor(() => expect(saves).toHaveLength(2))

    expect(saves.map(save => save.patch)).toMatchObject([
      { display: { show_reasoning: true } },
      { display: { show_reasoning: false } }
    ])
    expect(saves.every(save => save.scope.profile === 'work')).toBe(true)
    expect(disk.home.display.show_reasoning).toBe(true)
  })

  it('ends on the real value with an error when the machine skips the write and answers ok', async () => {
    skipsWrites = true
    draw('chat-work', { key: 'display.show_reasoning' })
    fireEvent.click(await screen.findByRole('switch'))

    await waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(screen.getByRole('switch').getAttribute('aria-checked')).toBe('false'))
  })

  it('acts on the machine and agent that own the text, never on another chat or a shared id', async () => {
    disk.research = { display: { show_reasoning: false } }
    setSessions([row('shared', 'home'), { ...row('shared', 'research'), connection_id: 'mini' }])
    publishSessionState('rt-mini', {
      ...createClientSessionState('shared'),
      owner: { connectionId: 'mini', profile: 'research' }
    })

    draw('shared', { key: 'display.show_reasoning' }, 'rt-mini')
    fireEvent.click(await screen.findByRole('switch'))
    await waitFor(() => expect(saves.map(save => save.scope)).toEqual([{ connectionId: 'mini', profile: 'research' }]))
    cleanup()

    // No running session says which of the two machines it is.
    draw('shared', { key: 'display.show_reasoning' })
    expect(screen.queryByRole('switch')).toBeNull()
    cleanup()

    // Text outside a chat, with that chat still open in the main pane.
    $activeSessionId.set('rt-mini')
    const dispose = registry.register({
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: {
        name: 'setting',
        render: ({ attrs }: { attrs: Record<string, string> }) => <SettingDirective attrs={attrs} />
      },
      id: 'test.setting'
    })
    const outside = (owner?: ReturnType<typeof groupMessageOwner>) =>
      render(
        <QueryClientProvider client={queryClient}>
          <MessageTextContent media={false} owner={owner} text={'::setting{key="display.show_reasoning"}'} />
        </QueryClientProvider>
      )

    // Kanban text has no writer to name.
    outside()
    expect(await screen.findByText(/Open in Settings/)).toBeTruthy()
    expect(screen.queryByRole('switch')).toBeNull()
    cleanup()

    // A room message is its writer's, and only when the writer's machine is certain.
    const member = {
      installId: 'box-1',
      name: 'work',
      route: { connectionId: 'local', mode: 'local' as const, profile: 'work', targetProfile: 'work' },
      sourceScoped: true
    }
    const line = (gateway?: string) => ({
      from: { gateway, kind: 'member' as const, name: 'work', source: 'This device' }
    })
    expect(groupMessageOwner(line(), [member])).toBeNull()
    expect(groupMessageOwner(line('box-2'), [member])).toBeNull()

    outside(groupMessageOwner(line('box-1'), [member]))
    fireEvent.click(await screen.findByRole('switch'))
    await waitFor(() => expect(saves.at(-1)?.scope).toEqual({ connectionId: 'local', profile: 'work' }))
    dispose()
    $activeSessionId.set(null)
  })

  it('ends on the last choice when rows change while an earlier save is still running', async () => {
    let finish = () => {}
    slow = new Promise(resolve => (finish = resolve))
    Object.assign(disk.work.display, { platforms: {} })
    const first = draw('chat-work', { key: 'display.show_reasoning' })
    const second = draw('chat-work', { key: 'display.show_reasoning' })
    const other = draw('chat-work', { key: 'memory.memory_char_limit' })
    const reasoning = (view: typeof first) => view.container.querySelector('[role=switch]')!
    await waitFor(() => expect(reasoning(first) && reasoning(second)).toBeTruthy())
    const limit = await waitFor(() => other.container.querySelector('input')!)

    fireEvent.click(reasoning(first))
    await waitFor(() => expect(saves).toHaveLength(1))
    // The other copy of the same setting, flipped back before the first save lands.
    fireEvent.click(reasoning(second))
    fireEvent.change(limit, { target: { value: '3000' } })
    await new Promise(resolve => setTimeout(resolve, 650))
    expect(saves).toHaveLength(1)
    finish()

    await waitFor(() => expect(saves).toHaveLength(3))
    await waitFor(() =>
      expect(disk.work).toMatchObject({ display: { show_reasoning: false }, memory: { memory_char_limit: 3000 } })
    )
    await waitFor(() => expect(queryClient.isFetching()).toBe(0))
    expect([first, second].map(view => reasoning(view).getAttribute('aria-checked'))).toEqual(['false', 'false'])
    expect(limit.value).toBe('3000')
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('draws only a link for a safety key and for a chat whose owner is unknown', async () => {
    draw('chat-work', { key: 'approvals.mode' })
    expect(screen.getByRole('button').textContent).toContain('Open in Settings')
    cleanup()

    draw('chat-nobody-knows', { key: 'display.show_reasoning' })
    expect(screen.getByRole('button').textContent).toContain('Open in Settings')
    expect(screen.queryByRole('switch')).toBeNull()
    cleanup()

    // The classic shell has no in-chat row either: a link, never the raw directive.
    $shellChoice.set(false)
    draw('chat-work', { key: 'display.show_reasoning' })
    expect(screen.getByRole('button').textContent).toContain('Open in Settings')
  })

  it('is a control for a switch, a number and a fixed choice, a link for typed text and a provider', async () => {
    const speech = { piper: { voice: 'en_US-amy-medium' }, provider: 'piper', providers: { voxcpm: { command: 'x' } } }
    Object.assign(disk.work, { delegation: { reasoning_effort: 'low' }, tts: speech })

    for (const [key, role] of [
      ['display.show_reasoning', 'switch'],
      ['memory.memory_char_limit', 'spinbutton'],
      ['delegation.reasoning_effort', 'combobox']
    ]) {
      draw('chat-work', { key })
      expect(await screen.findByRole(role), key).toBeTruthy()
      cleanup()
    }

    // A choice the app does not ship was typed into the file, so it is edited on its page.
    Object.assign(disk.work, { delegation: { reasoning_effort: 'my-own' } })
    queryClient.clear()

    for (const key of ['tts.piper.voice', 'tts.provider', 'delegation.reasoning_effort']) {
      const { container } = draw('chat-work', { key })
      await waitFor(() => expect(container.textContent, key).toContain('Open in Settings'))
      expect(container.querySelector('input, [role=combobox], [role=switch], [data-setting-key]'), key).toBeNull()
      cleanup()
    }
  })

  it('shows a setting the administrator pinned as locked', async () => {
    lockedKeys = ['display.show_reasoning']
    draw('chat-work', { key: 'display.show_reasoning' })

    expect((await screen.findByRole('switch')).matches(':disabled')).toBe(true)
    expect(screen.getByText(/administrator/)).toBeTruthy()
    expect(screen.getByText('Open in Settings').closest('button')!.matches(':disabled')).toBe(false)
  })
})
