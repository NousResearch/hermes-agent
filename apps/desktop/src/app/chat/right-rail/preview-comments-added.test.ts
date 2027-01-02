// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { $expandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $previewTabs, closeRightRail, openPreview } from '@/store/preview'
import { $sessions } from '@/store/session'

import { noteCommentsAdded } from './preview-comments-added'

afterEach(() => {
  $expandedPane.set(null)
  $sessions.set([])
  closeRightRail()
  clearNotifications()
})

it('names the chat that got the comments, only while a page at full size hides it', () => {
  const url = 'https://docs.example/'
  $sessions.set([{ id: 'chat', title: 'Garden plan' }] as ReturnType<typeof $sessions.get>)
  openPreview({ kind: 'url', label: '', source: url, url }, 'chat')
  const [{ id }] = $previewTabs.get()

  noteCommentsAdded(1, id)
  expect($notifications.get()).toEqual([])
  $expandedPane.set(`preview-tile:${id}`)
  noteCommentsAdded(2, id)
  expect($notifications.get()[0].message).toBe('2 comments added to “Garden plan”')
})
