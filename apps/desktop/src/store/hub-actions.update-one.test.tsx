import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { translateNow } from '@/i18n'

import { $hubActions, notifyHubActionFailed, updateHubSkill } from './hub-actions'
import { $notifications, clearNotifications } from './notifications'

// Real store, API helpers and toast; only the Electron bridge is fake.

const posts: { body: unknown; path: string }[] = []
let refusal = ''

beforeEach(() => {
  posts.length = 0
  vi.stubGlobal('hermesDesktop', {
    api: async ({ body, path }: HermesApiRequest) => {
      posts.push({ body, path })
      throw new Error(`Error invoking remote method 'hermes:api': Error: ${refusal}`)
    }
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  clearNotifications()
  $hubActions.set({})
})

const message = async () => {
  await updateHubSkill('o/field-notes', 'field-notes', 'researcher').catch(error =>
    notifyHubActionFailed(error, 'Skill action failed', 'Field Notes')
  )

  return $notifications.get()[0]?.message
}

it.each([
  '405: {"detail":"Method Not Allowed"}',
  '404: {"detail":"No such API endpoint: /api/skills/hub/update-one"}',
  '404: {"detail":"Not Found"}'
])('says an older Hermes cannot update one skill, and asks for no bulk update (%s)', async answer => {
  refusal = answer

  expect(await message()).toBe(translateNow('skills.hub.updateOneUnsupported'))
  expect(posts).toEqual([{ body: { name: 'field-notes' }, path: '/api/skills/hub/update-one' }])
  expect($hubActions.get()['o/field-notes']?.running).toBe(false)
})

it("keeps a current Hermes's own refusal", async () => {
  refusal = '404: {"detail":"Profile \'researcher\' does not exist."}'

  expect(await message()).not.toBe(translateNow('skills.hub.updateOneUnsupported'))
})
