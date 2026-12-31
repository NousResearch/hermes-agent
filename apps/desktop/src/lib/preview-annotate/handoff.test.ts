// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { $workspaceOwnerKey } from '@/components/pane-shell/workspace-scope'
import {
  adoptNewSessionDraft,
  announceNewSessionDraftKey,
  freshDraftScope,
  rotateFreshDraftKey
} from '@/store/composer'
import { recordDraftedSession } from '@/store/drafted-sessions'
import { $sessions } from '@/store/session'

import {
  capturePreviewAnnotateDestination,
  composerForDestination,
  type PreviewAnnotateComposerDestination
} from './handoff'

const groupSurface = (group: string, composerKey: string, ownerKey: string) => {
  const element = document.createElement('div')
  element.dataset.previewAnnotateDestination = 'group'
  element.dataset.previewAnnotateGroup = group
  element.dataset.previewAnnotateComposerKey = composerKey
  element.dataset.previewAnnotateOwnerKey = ownerKey
  document.body.append(element)

  return element
}

const withRect = (element: Element, left: number, top: number, width: number, height: number) => {
  Object.defineProperty(element, 'getBoundingClientRect', {
    configurable: true,
    value: () => ({
      bottom: top + height,
      height,
      left,
      right: left + width,
      top,
      width,
      x: left,
      y: top,
      toJSON: () => ({})
    })
  })
}

beforeEach(() => {
  document.body.innerHTML = ''
  window.sessionStorage.clear()
  $workspaceOwnerKey.set(null)
})

describe('capturePreviewAnnotateDestination', () => {
  it('pins the group owned by the active workspace when multiple groups are visible', () => {
    groupSurface('Sales', 'id:sales', 'group:sales')
    groupSurface('Design', 'id:design', 'group:design')
    $workspaceOwnerKey.set('group:design')

    const destination = capturePreviewAnnotateDestination()

    expect(destination).toMatchObject({
      composerKey: 'id:design',
      group: 'Design',
      kind: 'group'
    })
  })

  it('pins the visible group nearest the Browser pop-out control when rooms are side by side', () => {
    const sales = groupSurface('Sales', 'id:sales', 'group:sales')
    const design = groupSurface('Design', 'id:design', 'group:design')
    const popOut = document.createElement('button')

    document.body.append(popOut)
    withRect(sales, 100, 0, 500, 700)
    withRect(design, 620, 0, 500, 700)
    withRect(popOut, 1160, 40, 24, 24)
    $workspaceOwnerKey.set('group:sales')

    const destination = capturePreviewAnnotateDestination(popOut)

    expect(destination).toMatchObject({
      composerKey: 'id:design',
      group: 'Design',
      kind: 'group'
    })
  })

  it('fails closed instead of choosing the first group when several are visible and no owner matches', () => {
    groupSurface('Sales', 'id:sales', 'group:sales')
    groupSurface('Design', 'id:design', 'group:design')

    expect(capturePreviewAnnotateDestination()).toBeNull()
  })
})

describe('composerForDestination', () => {
  let mounts = 0

  /** One chat pane, as a remount leaves it: always a new surface id. */
  const chat = (target: string, conversation?: string) => {
    const element = document.createElement('div')
    element.dataset.composerTarget = target
    element.dataset.composerSurfaceId = `mount-${++mounts}`

    if (conversation) {
      element.dataset.composerConversation = conversation
    }

    document.body.append(element)

    return element
  }

  const pinned = (conversationId?: string) =>
    capturePreviewAnnotateDestination(
      null,
      conversationId ? { conversationId } : 'active'
    ) as PreviewAnnotateComposerDestination

  it('follows a chat through a remount, and never the pane when it moves to another chat', () => {
    const pane = chat('main', 'chat-a')
    const destination = pinned()

    pane.remove()
    const remounted = chat('main', 'chat-a')
    expect(composerForDestination(destination)).toBe('main')

    remounted.dataset.composerConversation = 'chat-b'
    expect(composerForDestination(destination)).toBeNull()

    // The very pane it was opened from, now showing another chat.
    pane.dataset.composerConversation = 'chat-b'
    remounted.replaceWith(pane)
    expect(composerForDestination(destination)).toBeNull()

    chat('tile:chat-a', 'chat-a')
    expect(composerForDestination(destination)).toBe('tile:chat-a')
  })

  it('follows a new chat into the saved chat it became, and not into the next new chat', () => {
    const pane = chat('main')
    rotateFreshDraftKey()
    const destination = pinned()

    pane.remove()
    const remounted = chat('main')
    expect(composerForDestination(destination)).toBe('main')

    recordDraftedSession(freshDraftScope(), 'chat-a')
    remounted.dataset.composerConversation = 'chat-a'
    expect(composerForDestination(destination)).toBe('main')

    rotateFreshDraftKey()
    delete remounted.dataset.composerConversation
    expect(freshDraftScope()).not.toBe(destination.conversationId)
    expect(composerForDestination(destination)).toBeNull()
  })

  it('is not led to another chat that is opened, or restored after a reload, from the same pane', () => {
    const pane = chat('main')
    rotateFreshDraftKey()
    const destination = pinned()

    // What a restored chat does; only a first message makes the new chat one.
    announceNewSessionDraftKey('chat-b')
    adoptNewSessionDraft('chat-b')
    pane.dataset.composerConversation = 'chat-b'
    expect(composerForDestination(destination)).toBeNull()

    recordDraftedSession(destination.conversationId!, 'chat-a')
    recordDraftedSession(destination.conversationId!, 'chat-b')
    expect(composerForDestination(destination)).toBeNull()
    pane.dataset.composerConversation = 'chat-a'
    expect(composerForDestination(destination)).toBe('main')
  })

  it("pins the tab's own chat while it is covered, whatever is on screen beside it", () => {
    chat('main', 'chat-a')
    groupSurface('Sales', 'id:sales', 'group:sales')
    const destination = pinned('chat-b')

    expect(destination).toMatchObject({ conversationId: 'chat-b', kind: 'composer' })
    expect(composerForDestination(destination)).toBeNull()

    chat('tile:chat-b', 'chat-b')
    expect(composerForDestination(destination)).toBe('tile:chat-b')
  })

  it('pins the room a tab was opened in, and none that merely stands beside its chat', () => {
    groupSurface('Sales', 'id:sales', 'group:sales')
    const design = groupSurface('Design', 'id:design', 'group:design')
    const owner = { conversationId: 'chat-b', room: 'id:design' }
    expect(capturePreviewAnnotateDestination(null, owner)).toMatchObject({ composerKey: 'id:design', kind: 'group' })

    // Its room was closed, and it stays in the chat it is filed under.
    design.remove()
    chat('main', 'chat-b')
    expect(capturePreviewAnnotateDestination(null, owner)).toMatchObject({ conversationId: 'chat-b', kind: 'composer' })
    expect(capturePreviewAnnotateDestination(null, null)).toBeNull()
    expect(capturePreviewAnnotateDestination(null, { room: 'id:design' })).toBeNull()
  })

  it('takes two ids of one compressed chat for the same chat, and no other', () => {
    const pane = chat('main', 'tip-2')
    const destination = pinned()
    $sessions.set([
      { _lineage_root_id: 'root-1', id: 'tip-2' },
      { _lineage_root_id: 'root-9', id: 'tip-9' }
    ] as never)

    pane.dataset.composerConversation = 'root-1'
    expect(composerForDestination(destination)).toBe('main')

    // The same chat twice on screen: nothing says which.
    const twin = chat('tile:tip-2', 'tip-2')
    expect(composerForDestination(destination)).toBeNull()
    twin.remove()

    pane.dataset.composerConversation = 'root-9'
    expect(composerForDestination(destination)).toBeNull()
    $sessions.set([])
  })

  it('pins the chat the Browser tab belongs to when two are side by side', () => {
    chat('main', 'chat-a')
    chat('tile:chat-b', 'chat-b')

    expect(composerForDestination(pinned('chat-b'))).toBe('tile:chat-b')
  })
})
