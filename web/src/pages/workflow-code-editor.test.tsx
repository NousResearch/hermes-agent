// @vitest-environment jsdom
import { syntaxTree } from '@codemirror/language'
import { EditorView } from '@codemirror/view'
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'

import { WorkflowCodeEditor } from './workflow-code-editor'

vi.mock('@/themes', () => ({
  useTheme: () => ({ theme: { palette: { background: { hex: '#0d1117' } } } })
}))

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

it('wraps Markdown prompts and highlights prose as well as fenced Python', async () => {
  const container = document.createElement('div')
  document.body.append(container)
  const root = createRoot(container)
  const prompt = ['# Review jobs', '', 'Use `score`.', '', '```python', 'def score():', '    return 95', '```'].join(
    '\n'
  )
  try {
    await act(async () => {
      root.render(
        <WorkflowCodeEditor
          ariaLabel="Prompt"
          autoFocus={false}
          disabled={false}
          filePath="prompt.md"
          framed
          initialValue={prompt}
          onChange={vi.fn()}
        />
      )
    })
    const content = container.querySelector<HTMLElement>('[aria-label="Prompt"]')!
    const editor = EditorView.findFromDOM(content.closest<HTMLElement>('.cm-editor')!)!
    const tree = syntaxTree(editor.state)
    expect(tree.toString()).toContain('ATXHeading1')
    expect(tree.toString()).toContain('InlineCode')
    expect(tree.toString()).toContain('FencedCode')
    expect(tree.resolveInner(prompt.indexOf('return') + 1).name).toBe('return')
    expect(content.classList.contains('cm-lineWrapping')).toBe(true)
    expect([...content.querySelectorAll('.cm-line span')].map(span => span.textContent?.trim())).toEqual(
      expect.arrayContaining(['Review jobs', 'score', 'return'])
    )
  } finally {
    await act(async () => {
      root.unmount()
    })
    container.remove()
  }
})
