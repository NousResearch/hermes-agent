// HADESK-1365: LTR/RTL bidirectional text in Hermes Desktop chat and the
// composer. jsdom neither resolves `dir` nor applies styles.css, so these pin
// the attribute contract: under Auto each prose block, list/quote box and text
// table cell resolves its own direction from its subtree's first strong letter
// (nested boxes included), neutral blocks carry no dir, and code stays LTR.
// The stylesheet half (per-line plaintext, isolated chips, empty editor) lives
// in styles.css and is exercised by the component tests below.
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
  function renderMarkdown(text: string, textDirection?: 'ltr' | 'rtl') {
    return render(<MarkdownTextContent isRunning={false} text={text} textDirection={textDirection} />).container
  }

  it('resolves each block from its own first strong letter', () => {
    const container = renderMarkdown(MARKDOWN)
    const markdown = container.querySelector('.aui-md')

    expect(markdown?.hasAttribute('dir')).toBe(false)

    // Every prose block in this fixture is Hebrew, so each resolves RTL
    // itself — including the nested paragraph inside the bullet item.
    for (const selector of ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'ul', 'ol', 'blockquote', 'th', 'td']) {
      expect(container.querySelector(`.aui-md ${selector}`)?.getAttribute('dir'), selector).toBe('rtl')
    }

    // A list item inherits the direction its list box resolved; it carries no
    // vote of its own, so it can never flip the list's markers.
    expect(container.querySelector('.aui-md ol > li')?.hasAttribute('dir')).toBe(false)
    expect(container.querySelector('.aui-md ul > li')?.hasAttribute('dir')).toBe(false)
    expect(container.querySelector('.aui-md ul > li > p')?.getAttribute('dir')).toBe('rtl')
    expect(container.querySelector('.aui-md blockquote > p')?.getAttribute('dir')).toBe('rtl')

    const inline = [...container.querySelectorAll('.aui-md code')].find(code => code.textContent === 'npm start')

    expect(inline?.getAttribute('dir')).toBe('ltr')
    expect(container.querySelector('[data-slot="code-card"]')?.getAttribute('dir')).toBe('ltr')
    expect(container.querySelector('[data-slot="code-card"] pre')?.getAttribute('dir')).toBe('ltr')
  })

  it('keeps an English outer list when a nested list is Hebrew', () => {
    const container = renderMarkdown('- item\n  1. ראשון\n  2. שני')
    const list = container.querySelector('.aui-md ul')
    const nested = list?.querySelector('ol')

    expect(list?.getAttribute('dir')).toBe('ltr')
    expect(nested?.getAttribute('dir')).toBe('rtl')
  })

  it('keeps a Hebrew outer list when a nested list is English', () => {
    const container = renderMarkdown('- פריט\n  1. first\n  2. second')
    const list = container.querySelector('.aui-md ul')
    const nested = list?.querySelector('ol')

    expect(list?.getAttribute('dir')).toBe('rtl')
    expect(nested?.getAttribute('dir')).toBe('ltr')
  })

  it('resolves a quote holding only an RTL list', () => {
    const container = renderMarkdown('> - ראשון\n> - שני')
    const quote = container.querySelector('.aui-md blockquote')

    expect(quote?.getAttribute('dir')).toBe('rtl')
    expect(quote?.querySelector('ul')?.getAttribute('dir')).toBe('rtl')
  })

  it('resolves a quote holding only an RTL table', () => {
    const container = renderMarkdown('> | עמודה | שנייה |\n> | --- | --- |\n> | נתון | עוד |')
    const quote = container.querySelector('.aui-md blockquote')

    expect(quote?.getAttribute('dir')).toBe('rtl')
    expect(quote?.querySelector('th')?.getAttribute('dir')).toBe('rtl')
  })

  it('leaves numeric and neutral table cells dir-free so they inherit the table', () => {
    const container = renderMarkdown(
      [
        '| עברית | English | מספר |',
        '| --- | --- | --- |',
        '| נתון | text | 123 |',
        '| עוד | more | $42.00 |',
        '| — | — | — |'
      ].join('\n')
    )
    const cells = [...container.querySelectorAll('.aui-md td')]
    const byText = (text: string) => cells.find(cell => cell.textContent === text)

    expect(byText('נתון')?.getAttribute('dir')).toBe('rtl')
    expect(byText('text')?.getAttribute('dir')).toBe('ltr')
    for (const neutral of ['123', '$42.00', '—']) {
      expect(byText(neutral)?.hasAttribute('dir'), neutral).toBe(false)
    }
    expect(container.querySelector('.aui-md th')?.getAttribute('dir')).toBe('rtl')
  })

  it('stamps an explicit forced choice on nested blocks too', () => {
    const container = renderMarkdown(MARKDOWN, 'rtl')

    for (const selector of ['blockquote', 'li', 'ol', 'p', 'td', 'th', 'ul']) {
      expect(container.querySelector(`.aui-md ${selector}`)?.getAttribute('dir'), selector).toBe('rtl')
    }

    expect(container.querySelector('.aui-md blockquote > p')?.getAttribute('dir')).toBe('rtl')
  })

  it('anchors the column resize handle to the table direction, not the th text', () => {
    const container = renderMarkdown(MARKDOWN)
    const handle = container.querySelector('.aui-md th[dir="rtl"] [data-md-col-handle]')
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

  it('isolates a leading Latin chip so it cannot flip the Hebrew line', () => {
    const { container } = render(<UserMessageText text={'@file:`src/main.ts` שלום עולם'} />)
    const line = container.querySelector('[data-slot="aui_user-inline-text"]')
    const chip = container.querySelector('[data-slot="aui_directive-chip"]')

    expect(line?.getAttribute('dir')).toBe('auto')
    expect(chip?.getAttribute('dir')).toBe('auto')
  })

  it('isolates a URL chip too', () => {
    const { container } = render(<UserMessageText text={'@url:https://example.com/a עברית'} />)

    expect(container.querySelector('[data-slot="aui_user-inline-text"]')?.getAttribute('dir')).toBe('auto')
    expect(container.querySelector('[data-slot="aui_directive-chip"]')?.getAttribute('dir')).toBe('auto')
  })
})
