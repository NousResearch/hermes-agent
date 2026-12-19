import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { translateBots } from './i18n-test-helper'
import type { GroupMember } from './types'

// Group-composer mentions (#89049): the core composer's @-completion area
// doesn't mount inside workspace tiles, so the room's composers wrap the SDK
// input with a member-scoped popover of their own. Everything it inserts has
// to be a string parseGroupChatMentions resolves.

const { host } = vi.hoisted(() => ({ host: {} as Record<string, unknown> }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock } = await import('./group-test-utils')
  const base = await pluginSdkMock(host)
  const { en } = await import('@/i18n/en')

  return {
    ...base,
    Button: (props: React.ComponentProps<'button'>) => <button type="button" {...props} />,
    cn: (...values: unknown[]) => values.filter(Boolean).join(' '),
    Codicon: () => null,
    Input: (props: React.ComponentProps<'input'>) => <input {...props} />,
    RowButton: (props: React.ComponentProps<'button'>) => <button type="button" {...props} />,
    Textarea: (props: React.ComponentProps<'textarea'>) => <textarea {...props} />,
    useI18n: () => ({ t: en }),
    // The plugin bundle normally lands via `ctx.i18n.register` at load, so
    // without this every localized label renders empty.
    usePluginI18n: () => translateBots
  }
})

const MEMBERS: GroupMember[] = [
  { handle: 'alpha', name: 'alpha', title: '' },
  { handle: 'builder', name: 'builder', title: '' }
]

/** Render the composer the way a room does: value owned by the caller (the
 *  draft atom in production), popover scoped to the seated members. */
async function mount(initial = '') {
  const { GroupMentionInput } = await import('./group-chat-parts')
  const onChange = vi.fn()
  const onSubmitDraft = vi.fn()

  function Harness() {
    const [value, setValue] = useState(initial)

    return (
      <GroupMentionInput
        aria-label="Message Core"
        members={MEMBERS}
        onChange={next => {
          onChange(next)
          setValue(next)
        }}
        onSubmitDraft={onSubmitDraft}
        value={value}
      />
    )
  }

  render(<Harness />)

  return { input: screen.getByLabelText('Message Core') as HTMLTextAreaElement, onChange, onSubmitDraft }
}

/** Type `text`, then park the caret at `caret` (default: end of the text).
 *  The click is how the component re-reads the caret without a keystroke —
 *  jsdom does not preserve a selection across React's controlled re-write. */
function typeInto(input: HTMLTextAreaElement, text: string, caret = text.length) {
  fireEvent.change(input, { target: { value: text } })
  input.setSelectionRange(caret, caret)
  fireEvent.click(input)
}

const options = () => screen.queryAllByRole('button').map(button => button.textContent || '')

beforeEach(() => {
  vi.resetModules()
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('the @-token at the caret', () => {
  it('opens the popover on a token that begins a word', async () => {
    const { input } = await mount()

    typeInto(input, 'hey @al')

    expect(options().some(label => label.startsWith('@alpha'))).toBe(true)
  })

  it('offers @everyone and @all as the room-wide broadcast quick picks', async () => {
    const { input } = await mount()

    typeInto(input, '@')

    expect(options().some(label => label.startsWith('@everyone'))).toBe(true)
    expect(options().some(label => label.startsWith('@all'))).toBe(true)
  })

  it('narrows to @everyone as the query grows', async () => {
    const { input } = await mount()

    typeInto(input, 'ping @every')

    expect(options().filter(label => label.startsWith('@everyone'))).toHaveLength(1)
    expect(options().some(label => label.startsWith('@alpha'))).toBe(false)
  })

  it('stays closed mid-word, on plain text, and with the caret before the @', async () => {
    const { input } = await mount()

    typeInto(input, 'email me a@b')

    expect(options()).toHaveLength(0)

    typeInto(input, 'plain text')

    expect(options()).toHaveLength(0)

    typeInto(input, 'hey @al', 3)

    expect(options()).toHaveLength(0)
  })
})

describe('insertion', () => {
  it('writes exactly "@handle " — the shape parseGroupChatMentions resolves', async () => {
    const { input, onChange } = await mount()

    typeInto(input, 'hey @al')
    const option = screen.getAllByRole('button').find(button => button.textContent?.startsWith('@alpha'))
    fireEvent.mouseDown(option!)

    expect(onChange).toHaveBeenLastCalledWith('hey @alpha ')
  })

  it('preventDefaults the mousedown so the input keeps focus', async () => {
    const { input } = await mount()

    typeInto(input, 'hey @al')
    const option = screen.getAllByRole('button').find(button => button.textContent?.startsWith('@alpha'))

    // fireEvent returns false when a handler called preventDefault.
    expect(fireEvent.mouseDown(option!)).toBe(false)
  })

  it('replaces the whole token, not just the typed suffix', async () => {
    const { input, onChange } = await mount()

    typeInto(input, '@bui and then some', 4)
    const option = screen.getAllByRole('button').find(button => button.textContent?.startsWith('@builder'))
    fireEvent.mouseDown(option!)

    expect(onChange).toHaveBeenLastCalledWith('@builder  and then some')
  })

  it('lists every seated member under a bare @, keyed by handle', async () => {
    const { input } = await mount()

    typeInto(input, '@')

    // Handles only — a profile name that never resolved would surface as
    // "@undefined" and route to nobody.
    expect(options().some(label => label.startsWith('@alpha'))).toBe(true)
    expect(options().some(label => label.startsWith('@builder'))).toBe(true)
    expect(options().some(label => label.startsWith('@undefined'))).toBe(false)
  })
})

describe('keyboard (#89884)', () => {
  it('submits on Enter and leaves Shift+Enter to the textarea', async () => {
    const { input, onSubmitDraft } = await mount('a room prompt')

    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onSubmitDraft).toHaveBeenCalledTimes(1)

    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })

    expect(onSubmitDraft).toHaveBeenCalledTimes(1)
  })

  it('inserts the highlighted mention on Enter while the popover is open', async () => {
    const { input, onChange, onSubmitDraft } = await mount()

    typeInto(input, 'hey @alp')
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onChange).toHaveBeenLastCalledWith('hey @alpha ')
    expect(onSubmitDraft).not.toHaveBeenCalled()
  })

  // #93528: Enter here confirms composed Chinese/Japanese/Korean text. It must
  // neither insert a mention nor submit the draft. isComposing covers Chromium;
  // keyCode 229 covers macOS Chinese IMEs that fire Enter after compositionend
  // with isComposing already false.
  it('swallows IME composition Enters (#93528)', async () => {
    const { input, onSubmitDraft } = await mount('中文')

    fireEvent.keyDown(input, { isComposing: true, key: 'Enter' })
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 })

    expect(onSubmitDraft).not.toHaveBeenCalled()
  })
})

// #91706: a command approval in a room could be SELECTED but never sent — the
// footer "Respond" button sat off-screen or under an overflowing code block.
// Approvals are a closed choice set, so the click itself is the answer.
describe('approval card (#91706)', () => {
  const entry = {
    at: 1,
    choices: ['once', 'session', 'always', 'deny'],
    command: 'rm -rf /tmp/scratch',
    group: 'Core',
    kind: 'approval' as const,
    member: 'alpha',
    memberKey: 'alpha',
    multiSelect: false,
    question: '',
    requestId: 'req-1',
    sessionId: 'sid-1',
    thread: 't1'
  }

  it('submits the clicked choice at once, with no second Respond click', async () => {
    const answer = vi.fn(async () => undefined)
    vi.doMock('./group-turns', () => ({ answerGroupClarify: answer }))
    vi.doMock('./group-chat', () => ({ appendGroupChatEntry: vi.fn() }))

    try {
      const { GroupClarifyCard } = await import('./group-chat-parts')

      render(<GroupClarifyCard entry={entry} members={MEMBERS} />)

      expect(screen.queryByRole('button', { name: 'Respond' })).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: 'Allow once' }))
      // A second click while the first is in flight must not double-submit.
      fireEvent.click(screen.getByRole('button', { name: 'Allow this session' }))

      await vi.waitFor(() => expect(answer).toHaveBeenCalledTimes(1))
      expect(answer).toHaveBeenCalledWith(entry, MEMBERS[0], 'once')
    } finally {
      vi.doUnmock('./group-turns')
      vi.doUnmock('./group-chat')
      vi.resetModules()
    }
  })
})

// A phone keyboard's only "line break" key is Enter, and this field's Enter
// submits — so on a coarse pointer Enter must open a line and only the Send
// button may send. A fine pointer keeps the existing contract untouched.
//
// `beforeEach` runs `vi.resetModules()`, so the atom must be imported inside the
// test: a static import would be a different instance from the one the freshly
// imported component reads.
async function setTouchPointer(on: boolean) {
  const { $touchPointer } = await import('@/lib/touch-interaction')

  $touchPointer.set(on)
}

describe('the group composer Enter key on a phone keyboard', () => {
  it('opens a line instead of submitting on a coarse pointer', async () => {
    await setTouchPointer(true)
    const { input, onChange, onSubmitDraft } = await mount('hi')

    input.setSelectionRange(2, 2)
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onSubmitDraft).not.toHaveBeenCalled()
    expect(onChange).toHaveBeenCalledWith('hi\n')
  })

  it('inserts at the caret, leaving the rest of the draft intact', async () => {
    await setTouchPointer(true)
    const { input, onChange } = await mount('ab')

    input.setSelectionRange(1, 1)
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onChange).toHaveBeenCalledWith('a\nb')
  })

  it('keeps Cmd/Ctrl+Enter as a submit on a coarse pointer', async () => {
    await setTouchPointer(true)
    const { input, onChange, onSubmitDraft } = await mount('hi')

    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true })

    expect(onSubmitDraft).toHaveBeenCalledTimes(1)
    expect(onChange).not.toHaveBeenCalled()
  })

  it('replaces a selection with exactly one newline', async () => {
    await setTouchPointer(true)
    const { input, onChange } = await mount('abcd')

    input.setSelectionRange(1, 3)
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onChange).toHaveBeenCalledWith('a\nd')
  })

  it('still submits on a fine pointer', async () => {
    await setTouchPointer(false)
    const { input, onChange, onSubmitDraft } = await mount('hi')

    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onSubmitDraft).toHaveBeenCalledTimes(1)
    expect(onChange).not.toHaveBeenCalled()
  })

  it('labels the keyboard action key Return on a coarse pointer', async () => {
    await setTouchPointer(true)
    const { input } = await mount('hi')

    expect(input.getAttribute('enterkeyhint')).toBe('enter')
  })

  it('leaves the hint to the browser on a fine pointer', async () => {
    await setTouchPointer(false)
    const { input } = await mount('hi')

    expect(input.hasAttribute('enterkeyhint')).toBe(false)
  })
})
