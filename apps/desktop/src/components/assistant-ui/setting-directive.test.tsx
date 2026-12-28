// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { queryClient } from '@/lib/query-client'
import { $activeGatewayProfile } from '@/store/profile'
import { setSessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { SettingDirective } from './setting-directive'

type Scope = { connectionId: string; profile: string }

const disk: Record<string, { display: { show_reasoning: boolean } }> = {}
let lockedKeys: string[] = []
let skipsWrites = false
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

    if (!skipsWrites) {
      Object.assign(disk[scope.profile].display, patch.display)
    }

    return { ok: true }
  }
}))

vi.mock('@/store/notifications', async original => ({ ...(await original<object>()), notifyError }))

const row = (id: string, profile: string) =>
  ({ connection_id: 'local', id, profile, title: id }) as unknown as SessionInfo

function draw(sessionId: null | string, attrs: Record<string, string>) {
  return render(
    <QueryClientProvider client={queryClient}>
      <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $busy: atom(false), $transcriptStoredId: atom(sessionId) }}>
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
