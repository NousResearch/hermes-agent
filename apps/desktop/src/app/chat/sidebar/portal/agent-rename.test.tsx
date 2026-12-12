/**
 * HADESK-282: renaming an agent from the sessions sidebar's Edit dialog must
 * update the name that sidebar shows — immediately, and after a reload.
 *
 * The sidebar reads `useSimplifiedAgents`, whose labels used to come from a
 * profile-list round trip alone; the save itself writes its local title first.
 * This drives the real dialog and the real hook together.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { I18nProvider } from '@/i18n'
import { registerPluginLocales } from '@/i18n/plugin-i18n'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { EditProfileDialog } from '@/plugins/hermes-bots/edit-profile-dialog'
import { BOTS_LOCALES } from '@/plugins/hermes-bots/i18n'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'

import { useSimplifiedAgents } from '../use-simplified-agents'

interface ServerProfile {
  revision: number
  title: string
}

const server = vi.hoisted(() => ({ profiles: new Map<string, ServerProfile>() }))

const mocks = vi.hoisted(() => ({
  configure: [] as Record<string, unknown>[],
  notify: vi.fn()
}))

function configureNames(params: Record<string, unknown>) {
  mocks.configure.push(structuredClone(params))
  const name = String(params.name || '')
  const entry = server.profiles.get(name)

  if (!entry) {
    return { applied: { ui_meta: false } }
  }

  const meta = (params.ui_meta as Record<string, Record<string, unknown>> | undefined)?.['hermes-bots'] || {}
  entry.title = String(meta.title ?? entry.title)
  entry.revision += 1

  return { applied: { ui_meta: true } }
}

function listNames() {
  return {
    profiles: [...server.profiles].map(([name, profile]) => ({
      name,
      ui_meta: profile.title ? { 'hermes-bots': { title: profile.title } } : {},
      ui_meta_revisions: { 'hermes-bots': profile.revision }
    }))
  }
}

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      notify: mocks.notify,
      request: vi.fn(async (method: string, params: Record<string, unknown>) =>
        method === 'profiles.list' ? listNames() : method === 'profiles.configure' ? configureNames(params) : {}
      ),
      requestProfile: vi.fn(
        async (_route: unknown, method: string, params: Record<string, unknown>) =>
          method === 'profiles.list' ? listNames() : method === 'profiles.configure' ? configureNames(params) : {}
      )
    }
  }
})

/** Both consumers in one tree: the sessions sidebar's agent list and the dialog. */
function SessionsSidebarProbe() {
  const { agents } = useSimplifiedAgents([])

  return (
    <ul>
      {agents.map(agent => (
        <li data-agent={agent.profile} key={agent.id}>
          {agent.label}
        </li>
      ))}
    </ul>
  )
}

let dispose: (() => void) | undefined

function mount(profile: string) {
  dispose = registerPluginLocales('hermes-bots', BOTS_LOCALES)

  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <SessionsSidebarProbe />
        <EditProfileDialog
          bot={{ connectionId: 'local', connectionKind: 'local', name: profile, sourceScoped: true }}
          onClose={() => undefined}
          open
        />
      </QueryClientProvider>
    </I18nProvider>
  )
}

function agentName(profile: string) {
  return screen.getByText((_content, element) => element?.getAttribute('data-agent') === profile)?.textContent
}

beforeAll(() => {
  Element.prototype.scrollIntoView = () => undefined
})

beforeEach(() => {
  // A local window publishes its own source; the sidebar's owner id and the
  // saved meta key (`local::<profile>`) name the same agent.
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
})

afterEach(() => {
  cleanup()
  dispose?.()
  vi.clearAllMocks()
  server.profiles.clear()
  $profiles.set([])
  $botMeta.set({})
  $fleetRoster.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
})

it.each([
  ['default', 'Hermes', 'Nova'],
  ['research', 'research', 'Research Buddy']
])('edits %s from the sessions sidebar and shows the new name on Save', async (profile, before, after) => {
  server.profiles.set(profile, { revision: 0, title: '' })
  $profiles.set([{ is_default: profile === 'default', name: profile }] as typeof $profiles.value)
  mount(profile)

  expect(agentName(profile)).toBe(before)

  // The dialog's only free-text-with-input is the Title field (Description is a
  // textarea); it opens with the bot's current title.
  const title = document.querySelector('input')!

  fireEvent.change(title, { target: { value: after } })
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))

  // The sessions sidebar shows the save before the backend round trip lands —
  // the local title is what makes a rename visible on every gateway, including
  // ones that cannot store ui_meta.
  await waitFor(() => expect(agentName(profile)).toBe(after))

  // Persisted, not just painted: the backend holds the new title.
  const configure = mocks.configure.at(-1)
  expect(configure).toMatchObject({ name: profile, ui_meta: { 'hermes-bots': { title: after } } })
  expect(server.profiles.get(profile)?.title).toBe(after)
})

it('keeps the renamed name after a reload picks the profile list back up', async () => {
  server.profiles.set('default', { revision: 0, title: '' })
  $profiles.set([{ is_default: true, name: 'default' }] as typeof $profiles.value)

  // A relaunch rehydrates both sources: the profile list's bot_title and the
  // plugin's persisted local record.
  $profiles.set([{ bot_title: 'Nova', is_default: true, name: 'default' }] as typeof $profiles.value)

  render(<SessionsSidebarProbe />)
  await act(async () => undefined)

  expect(agentName('default')).toBe('Nova')
})
