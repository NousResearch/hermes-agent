// HADESK-1365: LTR/RTL bidirectional text in Hermes Desktop chat and the
// composer. jsdom neither resolves `dir="auto"` nor applies styles.css, so
// these pin the attribute contract: each top-level prose block and user line
// resolves its own direction, nested blocks inside an auto list/quote box stay
// attribute-free so that box can resolve from their text, and code opts out to
// `dir="ltr"` on the element that renders it. The stylesheet half (per-line
// plaintext, isolation, logical list padding) is covered in real Chromium.
import { AssistantRuntimeProvider, ExportedMessageRepository, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessage, ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ChatBar } from '@/app/chat/composer'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import type { ChatBarState } from '@/app/chat/composer/types'
import { MarkdownTextContent } from '@/components/assistant-ui/markdown-text'
import { I18nProvider } from '@/i18n'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { UserMessageText } from './user-message-text'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(cleanup)

const HEBREW = 'שלום עולם, מה שלומך?'

const ARABIC = 'مرحبا بالعالم، كيف حالك؟'

const MARKDOWN = [
  '# כותרת ראשית',
  '## כותרת בעברית',
  '### כותרת שלישית',
  '#### כותרת רביעית',
  '##### כותרת חמישית',
  '###### כותרת שישית',
  '',
  'פסקה בעברית עם `npm start` בתוכה.',
  '',
  '1. ראשון',
  '2. שני',
  '',
  '- פריט ראשון',
  '',
  '  פסקה בתוך הפריט',
  '',
  '> ציטוט בעברית',
  '',
  '| עמודה | שנייה |',
  '| --- | --- |',
  '| נתון | עוד |',
  '',
  '```bash',
  'npm ci',
  '```'
].join('\n')

const chatBarState: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function EditHarness() {
  const repository = ExportedMessageRepository.fromArray([userMessage('user-1', HEBREW), assistantMessage()])
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: repository,
    isRunning: false,
    setMessages: () => {},
    onNew: async () => {},
    onEdit: async () => {},
    onCancel: async () => {},
    onReload: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

function ComposerHarness() {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            state={chatBarState}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

describe('composer direction', () => {
  it('gives the rich input dir="auto"', () => {
    const { container } = render(<ComposerHarness />)

    expect(container.querySelector(`[data-slot="${RICH_INPUT_SLOT}"]`)?.getAttribute('dir')).toBe('auto')
  })

  it('gives the inline message editor dir="auto"', async () => {
    render(<EditHarness />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit message' }))

    const editor = await screen.findByRole('textbox', { name: 'Edit message' })

    expect(editor.getAttribute('dir')).toBe('auto')
  })
})

describe('assistant markdown direction', () => {
  it('puts dir="auto" on top-level blocks and leaves nested blocks unstamped', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={MARKDOWN} />)
    const markdown = container.querySelector('.aui-md')

    expect(markdown?.hasAttribute('dir')).toBe(false)

    // Top-level prose blocks carry the vote themselves. `p` is the standalone
    // paragraph before the lists, the only top-level one in this fixture.
    for (const selector of ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'ul', 'ol', 'blockquote', 'th', 'td']) {
      expect(container.querySelector(`.aui-md ${selector}`)?.getAttribute('dir')).toBe('auto')
    }

    // Nested blocks must stay attribute-free: HTML's dir=auto algorithm skips
    // descendants carrying their own dir (including `auto`), so a nested
    // <li>/<p> would hide the text from its <ul>/<ol>/<blockquote> and leave
    // that box resolving LTR — wrong padding/border side, clipped bullets.
    const orderedItem = container.querySelector('.aui-md ol > li')
    const bulletItem = container.querySelector('.aui-md ul > li')

    expect(orderedItem?.hasAttribute('dir')).toBe(false)
    expect(bulletItem?.hasAttribute('dir')).toBe(false)
    expect(bulletItem?.querySelector('p')?.hasAttribute('dir')).toBe(false)
    expect(container.querySelector('.aui-md blockquote > p')?.hasAttribute('dir')).toBe(false)

    const inline = [...container.querySelectorAll('.aui-md code')].find(code => code.textContent === 'npm start')

    expect(inline?.getAttribute('dir')).toBe('ltr')
    expect(container.querySelector('[data-slot="code-card"]')?.getAttribute('dir')).toBe('ltr')
    expect(container.querySelector('[data-slot="code-card"] pre')?.getAttribute('dir')).toBe('ltr')
  })

  it('stamps an explicit forced choice on nested blocks too', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={MARKDOWN} textDirection="rtl" />)

    for (const selector of ['blockquote', 'li', 'ol', 'p', 'ul']) {
      expect(container.querySelector(`.aui-md ${selector}`)?.getAttribute('dir')).toBe('rtl')
    }

    expect(container.querySelector('.aui-md blockquote > p')?.getAttribute('dir')).toBe('rtl')
  })

  it('anchors the column resize handle to the table direction, not the th text', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={MARKDOWN} />)
    const handle = container.querySelector('.aui-md th[dir="auto"] [data-md-col-handle]')
    const classes = handle?.getAttribute('class')?.split(' ') ?? []

    expect(classes).toContain('-right-1')
    expect(classes).toContain('[table:dir(rtl)_&]:right-auto')
    expect(classes).toContain('[table:dir(rtl)_&]:-left-1')
    expect(classes).not.toContain('-end-1')
  })
})

describe('user message direction', () => {
  it('resolves Hebrew and Arabic lines and keeps code LTR', () => {
    const { container } = render(
      <UserMessageText text={`${HEBREW} \`npm start\`\n${ARABIC}\n\`\`\`sh\nnpm ci\n\`\`\``} />
    )

    const line = container.querySelector('[data-slot="aui_user-inline-text"]')
    const inline = container.querySelector('[data-slot="aui_user-inline-code"]')
    const fence = container.querySelector('[data-slot="aui_user-fence"]')

    expect(line?.getAttribute('dir')).toBe('auto')
    expect(inline?.getAttribute('dir')).toBe('ltr')
    expect(fence?.getAttribute('dir')).toBe('ltr')
    expect(fence?.querySelector('code')?.getAttribute('dir')).toBe('ltr')
  })
})
