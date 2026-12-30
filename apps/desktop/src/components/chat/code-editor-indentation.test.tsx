import { EditorView, runScopeHandlers } from '@codemirror/view'
import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { CodeEditor } from './code-editor'

// jsdom has no text layout, and CodeMirror measures on the first frame it gets.
beforeEach(() => {
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

const press = (view: EditorView, key: string) =>
  runScopeHandlers(view, new KeyboardEvent('keydown', { key, keyCode: key === 'Tab' ? 9 : 13 }), 'editor')

// `|` is the cursor in both columns.
it.each<[string, string, string, string, string]>([
  ['Makefile recipe', 'Makefile', 'Tab', 'all:\n|', 'all:\n\t|'],
  ['Makefile mostly aligned with spaces', 'Makefile', 'Tab', 'A = 1 \\\n  2 \\\n  3\nall:\n|', 'A = 1 \\\n  2 \\\n  3\nall:\n\t|'],
  ['Makefile condition body', 'Makefile', 'Enter', 'ifeq (a,a)\n  B = 1|\nendif', 'ifeq (a,a)\n  B = 1\n  |\nendif'],
  ['new Python file', 'new.py', 'Enter', 'def a():|', 'def a():\n    |'],
  ['Python method', 'a.py', 'Enter', 'class A:\n    def b(self):|', 'class A:\n    def b(self):\n        |'],
  ['Python by two', 'a.py', 'Enter', 'if a:\n  b()\nif c:|', 'if a:\n  b()\nif c:\n  |'],
  ['TypeScript by tab', 'a.ts', 'Tab', 'if (a) {\n\tb()\n}\n|', 'if (a) {\n\tb()\n}\n\t|'],
  ['block comments say nothing', 'a.js', 'Tab', '/*\n * a\n * b\n */\nif (a) {\n    b()\n}\n|', '/*\n * a\n * b\n */\nif (a) {\n    b()\n}\n    |'],
  ['mixed, mostly spaces', 'a.js', 'Tab', 'a {\n    b\n    c\n\td\n}\n|', 'a {\n    b\n    c\n\td\n}\n    |'],
  ['YAML never gets a tab', 'a.yml', 'Tab', 'a:\n\tb: 1\n\tc: 1\n|', 'a:\n\tb: 1\n\tc: 1\n  |'],
  ['Python with example text by four', 'a.py', 'Enter', '"""Usage:\n    a\nExamples:\n    b\n"""\ndef run():|\n  return 1', '"""Usage:\n    a\nExamples:\n    b\n"""\ndef run():\n  |\n  return 1'],
  ['Python with aligned arguments', 'a.py', 'Enter', 'a = f(\n        1)\nb = f(\n        2)\ndef run():|\n    return 1', 'a = f(\n        1)\nb = f(\n        2)\ndef run():\n    |\n    return 1'],
  ['YAML with text blocks by four', 'a.yml', 'Tab', 'a: >\n    One:\n        x\n\n    two\nb: >-\n    Three\nserver:\n  host: h\n|', 'a: >\n    One:\n        x\n\n    two\nb: >-\n    Three\nserver:\n  host: h\n  |'],
  ['YAML lists', 'a.yml', 'Tab', '- a:\n    b: 1\n- a:\n    b: 1\n|', '- a:\n    b: 1\n- a:\n    b: 1\n  |'],
  ['no evidence', 'a.json', 'Tab', '|', '  |']
])('indents the way the file does: %s', async (_name, filePath, key, before, after) => {
  let text = before.replace('|', '')
  const { container } = render(<CodeEditor filePath={filePath} initialValue={text} onChange={value => (text = value)} />)
  const view = EditorView.findFromDOM(container.querySelector<HTMLElement>('.cm-content')!)!
  view.dispatch({ selection: { anchor: before.indexOf('|') } })

  // Enter after a colon needs the language, which loads on demand.
  if (filePath.endsWith('.py')) {
    await waitFor(() => expect(container.querySelector('.cm-line span')).toBeTruthy(), { timeout: 10_000 })
  }

  press(view, key)

  expect(text).toBe(after.replace('|', ''))
  expect(view.state.selection.main.head).toBe(after.indexOf('|'))
})
