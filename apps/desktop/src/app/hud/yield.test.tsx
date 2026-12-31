import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { ClarifyToolPending } from '@/components/assistant-ui/clarify/pending'
import { PendingApprovalStack } from '@/components/assistant-ui/tool/approval'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { type ClarifyRequest, clearClarifyRequest, setClarifyRequest } from '@/store/clarify'
import { clearSessionDraft, mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $activeSessionId } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { ChatBar } from '../chat/composer'
import { RICH_INPUT_SLOT } from '../chat/composer/rich-editor'

import { useHudYield } from './yield'

// The HUD's real message box and the real cards above it, wired to the question a Dock click asks.

const CHAT = 'chat'
let ask: (() => boolean) | undefined

function Runtime({ children }: { children: ReactNode }) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: true,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>
}

function Hud({ box = true, children }: { box?: boolean; children?: ReactNode }) {
  useHudYield()

  return (
    <Runtime>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          {children}
          {box && (
            <ChatBar
              busy
              disabled={false}
              freshDraftKey="__new__:fresh"
              gateway={null}
              onCancel={vi.fn()}
              onSubmit={async () => true}
              queueSessionKey={CHAT}
              sessionId={CHAT}
              state={{
                model: { canSwitch: false, model: '', provider: '' },
                tools: { enabled: false, label: '' },
                voice: { active: false, enabled: false }
              }}
            />
          )}
        </I18nProvider>
      </MemoryRouter>
    </Runtime>
  )
}

const clickDock = () => (ask?.() === true ? 'HUD closes' : 'HUD stays')
// The box's hidden copy empties a frame after the box; until then the HUD stays.
const hudCloses = () => vi.waitFor(() => expect(clickDock()).toBe('HUD closes'))
const box = () => window.document.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

const type = (text: string) =>
  act(async () => {
    box().textContent = text
    fireEvent.input(box())
  })

beforeAll(() => {
  stubMenuDomApis()
  stubResizeObserver()
  window.hermesDesktop = {
    hud: { onYieldRequest: (answer: () => boolean) => ((ask = answer), () => undefined) }
  } as never
})

afterEach(() => {
  cleanup()
  clearAllPrompts()
  clearClarifyRequest()
  mainComposerScope.clear()
  clearSessionDraft(CHAT)
  $queuedPromptsBySession.set({})
  $activeSessionId.set(null)
  localStorage.clear()
})

it('closes a HUD with an empty message box, and keeps one with text', async () => {
  render(<Hud />)
  await hudCloses()

  await type('half a thought')
  expect(clickDock()).toBe('HUD stays')

  await type('')
  await hudCloses()
})

it('keeps a HUD whose message box is not there to be asked', () => {
  render(<Hud box={false} />)
  expect(clickDock()).toBe('HUD stays')
})

it('keeps a HUD with an attached file', () => {
  render(<Hud />)
  act(() => mainComposerScope.add({ id: 'f', kind: 'file', label: 'notes.pdf' }))
  expect(clickDock()).toBe('HUD stays')
})

it('keeps a HUD in which a queued message is being edited, also with its text deleted', async () => {
  enqueueQueuedPrompt(CHAT, { attachments: [], text: 'old words' })
  render(<Hud />)
  await hudCloses()

  fireEvent.click(screen.getByText(en.composer.queued(1)))
  fireEvent.click(await screen.findByRole('button', { name: en.composer.queueEdit }))
  await type('new words')
  expect(clickDock()).toBe('HUD stays')

  await type('')
  await vi.waitFor(() => expect(window.document.querySelector<HTMLTextAreaElement>('textarea')?.value).toBe(''))
  expect(clickDock()).toBe('HUD stays')
  expect(getQueuedPrompts(CHAT)[0]?.text).toBe('old words')
})

it('keeps a HUD with a pending question', () => {
  $activeSessionId.set(CHAT)
  const request: ClarifyRequest = {
    questions: [{ choices: null, multiSelect: false, qid: 'q', question: 'Which target?' }],
    requestId: 'r',
    sessionId: CHAT
  }
  setClarifyRequest(request)

  render(
    <Hud>
      <ClarifyToolPending onAnswered={vi.fn()} request={request} undelivered={false} />
    </Hud>
  )
  expect(clickDock()).toBe('HUD stays')

  // The words alone keep it too, when this window no longer knows of the request.
  fireEvent.change(window.document.querySelector('[data-slot=textarea]')!, { target: { value: 'the staging one' } })
  act(() => $activeSessionId.set(null))
  expect(clickDock()).toBe('HUD stays')
})

it('keeps a HUD with a pending approval', async () => {
  $activeSessionId.set(CHAT)
  setApprovalRequest({ command: 'rm -rf /tmp/x', description: 'dangerous command', sessionId: CHAT })
  render(
    <Hud>
      <PendingApprovalStack />
    </Hud>
  )
  expect(clickDock()).toBe('HUD stays')

  act(() => clearAllPrompts())
  await hudCloses()
})
