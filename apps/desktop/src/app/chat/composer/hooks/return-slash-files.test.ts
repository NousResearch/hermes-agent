import { afterEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import {
  type ComposerAttachment,
  createComposerAttachmentScope,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'

import { returnSlashFiles } from './return-slash-files'

const IMAGE = { id: 'img-1', kind: 'image', label: 'shot.png', path: '/tmp/shot.png' } as ComposerAttachment

afterEach(() => {
  stashSessionDraft('__new__:a', '', [])
  stashSessionDraft('__new__:b', '', [])
})

it('returns files to the exact fresh chat they left, not a newer fresh chat now on screen', () => {
  const scope = createComposerAttachmentScope()
  const text = { get: vi.fn(() => ''), set: vi.fn() }

  returnSlashFiles(
    scope,
    () => '__new__:a',
    () => '__new__:b',
    en.desktop,
    text
  )([IMAGE], { prefill: true })

  expect(scope.$attachments.get()).toEqual([])
  expect(text.set).not.toHaveBeenCalled()
  expect(takeSessionDraft('__new__:a').attachments.map(file => file.id)).toEqual(['img-1'])
  expect(takeSessionDraft('__new__:b').attachments).toEqual([])
})

it('appends an unsent command after what was typed since, on screen', () => {
  const scope = createComposerAttachmentScope()
  let draft = 'typed since'
  const text = { get: () => draft, set: (next: string) => void (draft = next) }

  returnSlashFiles(
    scope,
    () => '__new__:a',
    () => '__new__:a',
    en.desktop,
    text
  )([IMAGE], {
    prefill: true,
    text: '/steer late words'
  })

  expect(draft).toBe('typed since\n/steer late words')
  expect(scope.$attachments.get().map(file => file.id)).toEqual(['img-1'])
})

it('stashes an unsent command into its own draft when another chat is on screen', () => {
  const scope = createComposerAttachmentScope()

  returnSlashFiles(
    scope,
    () => '__new__:a',
    () => '__new__:b',
    en.desktop
  )([], { prefill: true, text: '/steer x' })

  expect(takeSessionDraft('__new__:a').text).toBe('/steer x')
})
