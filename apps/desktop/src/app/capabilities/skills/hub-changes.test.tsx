import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import type { SkillInfo } from '@/types/hermes'

import { UpdateSkillsButton } from '../catalog/update-skills-button'

import { SkillDetail } from './skill-detail'

// Real store and API helpers; only the Electron bridge is fake.

let running = true
const posts: string[] = []

const skill: SkillInfo = {
  category: '',
  description: '',
  enabled: true,
  hub_name: 'notes',
  name: 'Journal',
  path: '/skills/notes',
  provenance: 'hub'
}

const page = (profile: string) => (
  <QueryClientProvider client={queryClient}>
    <UpdateSkillsButton profile={profile} />
    <SkillDetail
      hub={{ name: 'notes', updateIdentifier: 'o/notes' }}
      onArchive={() => {}}
      onEdit={() => {}}
      profile={profile}
      skill={skill}
    />
  </QueryClientProvider>
)

const names = ['Update installed', 'Update: Journal', 'Remove: Journal']
const button = (name: string) => screen.getByRole<HTMLButtonElement>('button', { name })
const bulk = () => screen.getAllByRole<HTMLButtonElement>('button')[0]
const waiting = () => [bulk(), button(names[1]), button(names[2])].map(item => item.disabled)

beforeEach(() => {
  running = true
  posts.length = 0
  $activeGatewayProfile.set('default')
  vi.stubGlobal('hermesDesktop', {
    api: async ({ method, path }: HermesApiRequest) => {
      if (method === 'POST') {
        posts.push(path)
      }

      return path.startsWith('/api/actions/')
        ? { exit_code: running ? null : 0, lines: [], name: 'job', pid: 1, running }
        : { content: '# body', name: 'job', path: '' }
    }
  })
})

afterEach(() => {
  cleanup()
  clearNotifications()
  queryClient.clear()
  vi.unstubAllGlobals()
  $activeGatewayProfile.set('default')
})

it.each([
  ['the update of all skills', () => fireEvent.click(bulk()), '/api/skills/hub/update'],
  ['the update of one skill', () => fireEvent.click(button(names[1])), '/api/skills/hub/update-one'],
  [
    'a removal',
    async () => {
      fireEvent.click(button(names[2]))
      await waitFor(() => expect($confirmRequest.get()).toBeTruthy())
      settleConfirm(true)
    },
    '/api/skills/hub/uninstall'
  ]
])('%s holds back every other one for that agent, through a profile switch', async (_label, start, route) => {
  const { rerender } = render(page('researcher'))

  await act(async () => void (await start()))
  await waitFor(() => expect(posts).toEqual([route]))
  expect(waiting()).toEqual([true, true, true])

  // Another agent has its own skills; coming back, the process is still at work.
  act(() => $activeGatewayProfile.set('writer'))
  rerender(page('writer'))
  expect(waiting()).toEqual([false, false, false])
  act(() => $activeGatewayProfile.set('default'))
  rerender(page('researcher'))
  expect(waiting()).toEqual([true, true, true])

  running = false
  await waitFor(() => expect(waiting()).toEqual([false, false, false]), { timeout: 4000 })
})
