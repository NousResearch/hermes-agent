import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { expect, it } from 'vitest'

import { ClarifyPrompt } from '../components/prompts.js'
import { DEFAULT_THEME } from '../theme.js'

// Minimal raw-mode TTY stdin: the prompt's useInput needs setRawMode to mount.
class FakeInput extends EventEmitter {
  isRaw = false
  isTTY = true
  readableLength = 0
  read = () => null
  ref = () => {}
  setEncoding = () => {}
  setRawMode = (enabled: boolean) => {
    this.isRaw = enabled
  }
  unref = () => {}
}

const paint = (node: React.ReactElement) => {
  const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 30 })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const view = renderSync(node, {
    patchConsole: false,
    stdin: new FakeInput() as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  view.unmount()
  view.cleanup()

  return stripAnsi(frames.join('')).normalize() // Ink joins a split accent in some rows only
}

// [what the model wrote, what the user must read]; one string when nothing may change.
it.each<[string, string?]>([
  ['Which **branch strategy** for `feature/x`?', 'Which branch strategy for feature/x?'],
  ['Delete *.log and *.tmp'],
  ['Ignore src/*/*.ts and *this* too'],
  ['Delete **/*.log and **/*.tmp'],
  ['Keep src/** and lib/**, or **.log and dist/**'],
  ['Use $VAR/$OTHER or \\(x\\) or $\\hat{a}$ + $\\tilde{n}$ end'],
  ['Install flask==3.0.0 requests==2.32.0'],
  ['Square a**2 b**2, 2 ** 3 ** 4, f(**kwargs) and g(**opts)'],
  ['See [^1] and [^2], x^2^ y^2^, H~2~O, ~~old~~, __init__ and _it_'],
  ['Deploy?<br>Pick one'],
  ['<br>Which region?'],
  ['Read arr[i](x) or ![img](https://e.dev/i.png), `` a`b ``'],
  [
    '```bash **x**\nrm *.log *.tmp **now** `x`\n```\nthen **go**',
    '```bash **x**\nrm *.log *.tmp **now** `x`\n```\nthen go'
  ],
  ['~~~~\n~~~\n**a**\n~~~~\nand **b**', '~~~~\n~~~\n**a**\n~~~~\nand b'],
  ['    rm **a** `b`\n    ```\nthen **go**', '    rm **a** `b`\n    ```\nthen go'],
  ['Run **`rm **/*.log` now** or `a**b` in **src/lib**.', 'Run rm **/*.log now or a**b in src/lib.'],
  [
    '**Rebase:** *.ts with [the guide](https://e.dev/a_(b)), or https://e.dev/x.',
    'Rebase: *.ts with the guide (https://e.dev/a_(b)), or https://e.dev/x.'
  ],
  ['日本語**太字**です 👩‍👩‍👧 cafe\u0301 **bold tail** end', '日本語太字です 👩‍👩‍👧 café bold tail end']
])('shows %j without changing its meaning', (source, shown = source) => {
  const show = (cols: number, questions: object[]) =>
    paint(
      <ClarifyPrompt
        cols={cols}
        onCancel={() => {}}
        onQuestionAnswer={() => {}}
        req={{ questions, requestId: 'r1' } as never}
        t={DEFAULT_THEME}
      />
    )

  const squash = (text: string) => text.replace(/\s+/g, '')
  const wide = show(100, [
    { choices: [source, 'No'], qid: 'q1', question: source },
    { choices: [], qid: 'q2', question: source }
  ])

  for (const line of shown.split('\n')) {
    expect(wide.split(line).length, line).toBeGreaterThan(2) // the question and the choice
  }

  expect(wide).toContain(`· ${shown.split('\n')[0]}`) // the question that is not open yet

  for (const cols of [26, 31, 44]) {
    expect(squash(show(cols, [{ choices: [], qid: 'q1', question: source }]))).toContain(squash(`▸ ${shown}`))
  }
})
