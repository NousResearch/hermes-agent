import { describe, expect, it } from 'vitest'

import { turnController } from '../app/turnController.js'
import { latestCodeBlocks, latestCommands } from '../domain/copyTargets.js'

describe('copy scopes', () => {
  it('code: raw closed fences of the newest response that has any', () => {
    const blocks = latestCodeBlocks([
      { role: 'assistant', text: '```sh\nold\n```' },
      { role: 'assistant', text: 'Run:\n```bash\n  pip install x\n```\n~~~py\nprint(1)\n~~~\n```unclosed' },
      { role: 'assistant', text: 'no code' }
    ])

    expect(blocks).toEqual([
      { label: 'bash', text: '  pip install x' },
      { label: 'py', text: 'print(1)' }
    ])
  })

  it('code: skips the automatic diff of a file edit, keeps a diff the assistant wrote', () => {
    const reply = { role: 'assistant', text: '```bash\nmake\n```' }

    turnController.fullReset()
    turnController.pushInlineDiffSegment('--- a/foo.ts\n+++ b/foo.ts\n@@\n-old\n+new')
    const edit = turnController.segmentMessages
    turnController.fullReset()

    expect(edit).toHaveLength(1)
    expect(latestCodeBlocks([reply, ...edit])).toEqual([{ label: 'bash', text: 'make' }])
    expect(latestCodeBlocks([reply, { role: 'assistant', text: '```diff\n-a\n+b\n```' }])).toEqual([
      { label: 'diff', text: '-a\n+b' }
    ])
  })

  it('cmd: terminal commands that ran in the latest command-running turn only', () => {
    const cmds = latestCommands([
      { role: 'user', text: 'old' },
      { args: { command: 'echo stale' }, name: 'terminal', role: 'tool' },
      { role: 'user', text: 'do it' },
      { args: { path: 'x' }, name: 'read_file', role: 'tool' },
      { args: { command: 'make test' }, name: 'terminal', role: 'tool' },
      { args: { command: 'git status' }, name: 'terminal', role: 'tool' },
      { args: { command: 'rm -rf build' }, name: 'terminal', not_run: true, role: 'tool' },
      { role: 'assistant', text: 'done' },
      { role: 'user', text: 'clean up' },
      { args: { command: 'rm -rf dist' }, name: 'terminal', not_run: true, role: 'tool' }
    ])

    expect(cmds.map(c => c.text)).toEqual(['make test', 'git status'])
  })
})
