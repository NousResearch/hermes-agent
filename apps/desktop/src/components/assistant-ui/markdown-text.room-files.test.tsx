import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MessageTextContent } from './markdown-text'

// A hosted group room message often carries an absolute local path in backticks:
//   台账 `/workspace/personal/cross-im/task-status.md` 已补一行
// In a room on THIS gateway that path should open through the preview pipeline
// (a file card), while foreign/imported history keeps it inert.
describe('room messages: inline-code local paths', () => {
  afterEach(cleanup)

  it('turns a backticked absolute path into a preview attachment when allowLocalFile is set', async () => {
    render(
      <MessageTextContent
        allowLocalFile
        media={false}
        previewOnly
        text={'台账 `/workspace/personal/cross-im/task-status.md` 已补一行'}
      />
    )

    await screen.findByText('task-status.md')
    expect(screen.getByRole('button', { name: 'Open preview' })).toBeTruthy()
    expect(document.querySelector('code')).toBeNull()
  })

  it('keeps the path as plain inline code for foreign history (no allowLocalFile)', async () => {
    render(
      <MessageTextContent media={false} previewOnly text={'台账 `/workspace/personal/cross-im/task-status.md` 已补一行'} />
    )

    const code = await screen.findByText('/workspace/personal/cross-im/task-status.md')
    expect(code.tagName).toBe('CODE')
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })

  it('leaves ordinary inline code alone even with allowLocalFile', async () => {
    render(<MessageTextContent allowLocalFile media={false} previewOnly text={'run `system.info.get` to check'} />)

    const code = await screen.findByText('system.info.get')
    expect(code.tagName).toBe('CODE')
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })
})
