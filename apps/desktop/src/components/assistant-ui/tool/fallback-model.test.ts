import { afterEach, describe, expect, it } from 'vitest'

import { setRuntimeI18nLocale } from '@/i18n'

import {
  buildToolView,
  clampForDisplay,
  countDiffLineStats,
  inlineDiffFromResult,
  isPreviewableTarget,
  MAX_TOOL_RENDER_CHARS,
  prettyJson,
  toolCallFailed,
  type ToolPart,
  toolPreviewOutcome
} from './fallback-model'

const part = (overrides: Partial<ToolPart>): ToolPart => ({
  args: {},
  isError: false,
  result: {},
  toolCallId: 'call_1',
  toolName: 'vision_analyze',
  type: 'tool-call',
  ...overrides
})

afterEach(() => {
  setRuntimeI18nLocale('en')
})

describe('buildToolView image handling', () => {
  it('keeps local image paths for the activity renderer to resolve', () => {
    expect(buildToolView(part({ args: { path: '/Users/me/shot.png' } }), '').imageUrl).toBe('/Users/me/shot.png')
    expect(buildToolView(part({ result: { image_path: '/tmp/out.jpg' } }), '').imageUrl).toBe('/tmp/out.jpg')
    expect(
      buildToolView(part({ result: { screenshot_path: '/tmp/browser-shot.png' }, toolName: 'browser_exec' }), '')
        .imageUrl
    ).toBe('/tmp/browser-shot.png')
  })

  it('keeps fetchable data URLs', () => {
    const dataUrl = 'data:image/png;base64,AAAA'

    expect(buildToolView(part({ result: { image_url: dataUrl } }), '').imageUrl).toBe(dataUrl)
  })

  it('keeps remote http(s) image URLs', () => {
    const url = 'https://example.com/pic.webp'

    expect(buildToolView(part({ result: { url } }), '').imageUrl).toBe(url)
  })

  it('refuses UNC and remote-host file:// image paths in tool results', () => {
    expect(
      buildToolView(part({ result: { screenshot_path: '\\\\attacker.example\\share\\shot.png' }, toolName: 'browser_exec' }), '')
        .imageUrl
    ).toBe('')
    expect(
      buildToolView(part({ result: { screenshot_path: 'file://attacker.example/share/shot.png' }, toolName: 'browser_exec' }), '')
        .imageUrl
    ).toBe('')
    expect(
      buildToolView(part({ result: { image_path: '/\\attacker.example\\share\\shot.png' } }), '').imageUrl
    ).toBe('')
  })
})

describe('buildToolView terminal exit-code status', () => {
  const terminal = (result: Record<string, unknown>) => buildToolView(part({ result, toolName: 'terminal' }), '')

  // A non-zero exit code with real output is not a failure (grep no-match,
  // diff differences, piped commands surfacing the last stage's code, etc.) —
  // it should render as success so the card isn't painted red.
  it('treats non-zero exit with output as success', () => {
    expect(terminal({ exit_code: 7, output: 'node ... 5174 (LISTEN)' }).status).toBe('success')
    expect(terminal({ exit_code: 1, stdout: 'partial results' }).status).toBe('success')
  })

  it('distinguishes a command failure from an empty no-match exit', () => {
    expect(terminal({ exit_code: 127, output: '' }).status).toBe('error')
    expect(terminal({ exit_code: 1, output: '' }).status).toBe('notice')
  })

  // Explicit error signals still win regardless of output presence.
  it('keeps explicit error signals red even with output', () => {
    expect(terminal({ error: 'boom', exit_code: 0, output: 'partial' }).status).toBe('error')
    expect(buildToolView(part({ isError: true, result: { output: 'x' }, toolName: 'terminal' }), '').status).toBe(
      'error'
    )
  })

  it('keeps the command and exit code for the terminal transcript', () => {
    const view = buildToolView(
      part({
        args: { command: 'npm run check --workspace=apps/desktop' },
        result: { exit_code: 0, output: 'done' },
        toolName: 'terminal'
      }),
      ''
    )

    expect(view.terminalCommand).toBe('npm run check --workspace=apps/desktop')
    expect(view.terminalExitCode).toBe(0)
  })
})

describe('buildToolView error confidence', () => {
  it('keeps routine misses and returned diagnostic data out of destructive status', () => {
    const cases: Array<[Partial<ToolPart>, ReturnType<typeof buildToolView>['status']]> = [
      [
        {
          toolName: 'read_file',
          result: { error: 'File not found: /repo/session-view.ts', similar_files: ['/repo/session-view.tsx'] }
        },
        'notice'
      ],
      [{ toolName: 'read_file', isError: true, result: { error: 'File not found: /repo/session-view.ts' } }, 'notice'],
      [{ toolName: 'terminal', result: { exit_code: 0, output: '{"error":"a logged failure"}' } }, 'success'],
      [{ result: { error: 'none', message: 'No changes needed' } }, 'success'],
      [{ result: { status: 'no error', message: 'Ready' } }, 'success'],
      [{ result: { meta: { error: 'a previous attempt' }, data: { count: 1 } } }, 'success'],
      [{ toolName: 'read_file', result: { error: 'Permission denied reading /repo/private.ts' } }, 'error'],
      [{ toolName: 'patch', result: { error: 'File not found: /repo/session-view.ts' } }, 'error'],
      [
        {
          toolName: 'skill_manage',
          result: { success: false, error: 'SKILL.md content is over the limit', file_preview: 'ROLLBACK FAILED notes' }
        },
        'notice'
      ],
      [{ toolName: 'skill_manage', result: { success: false, error: "batch aborted, ROLLBACK FAILED for 'demo'" } }, 'error'],
      [{ result: { success: false, result: { output: { error: { message: 'Connection refused' } } } } }, 'error']
    ]

    for (const [overrides, status] of cases) {
      expect(buildToolView(part(overrides), '').status, JSON.stringify(overrides)).toBe(status)
    }
  })
})

describe('buildToolView envelope errors', () => {
  it('shows the event error when the result carries no explanation', () => {
    const view = buildToolView(
      part({
        isError: true,
        result: 'partial output',
        toolName: 'terminal',
        toolResultMetadata: { error: 'killed by signal 9' }
      }),
      ''
    )

    expect(view.status).toBe('error')
    expect(view.subtitle).toBe('killed by signal 9')
  })

  it('keeps an envelope-only read miss on the notice tier', () => {
    const view = buildToolView(
      part({
        isError: true,
        result: undefined,
        completedAt: 5,
        toolName: 'read_file',
        toolResultMetadata: { error: 'File not found: /repo/missing.ts' }
      }),
      ''
    )

    expect(view.status).toBe('notice')
  })
})

describe('buildToolView calls sealed without a result', () => {
  it('warns that a lost result is unavailable', () => {
    const view = buildToolView(part({ completedAt: 5, result: undefined, toolName: 'terminal' }), '')

    expect(view.status).toBe('warning')
  })

  it('shows a call the user interrupted as a neutral notice', () => {
    const view = buildToolView(part({ completedAt: 5, interrupted: true, result: undefined, toolName: 'terminal' }), '')

    expect(view.status).toBe('notice')
  })

  it('shows the real result when one arrived after the interruption', () => {
    const view = buildToolView(part({ completedAt: 5, interrupted: true, result: 'ok', toolName: 'terminal' }), '')

    expect(view.status).toBe('success')
    expect(view.title).not.toBe('Interrupted')
  })
})

describe('execute_code previews', () => {
  const run = (code: string, stdout = '') =>
    buildToolView(part({ args: { code }, result: { stdout }, toolName: 'execute_code' }), '')

  it('shows the loop after a long import and keeps the complete output', () => {
    const code = [
      'from hermes_tools import web_search,web_extract,read_file,write_file,search_files,patch,terminal',
      'results = [[], [], [], [], []]',
      'for i, r in enumerate(results):',
      '    print(i, r)'
    ].join('\n')
    const stdout = '0 []\n1 []\n2 []\n3 []\n4 []'
    const view = run(code, stdout)

    expect(view.title).toContain('for i, r in enumerate(results):')
    expect(view.title).not.toContain('import')
    expect(view.subtitle).toBe('0 [] · 1 [] · 2 []…')
    expect(view.stdout).toBe(stdout)
  })

  it('keeps the pending action and a descriptive comment', () => {
    const code = '# Compare invoices\nimport csv\nprint(rows)'
    const view = buildToolView(part({ args: { code }, result: undefined, toolName: 'execute_code' }), '')

    expect(view.title).toContain('Compare invoices')
    expect(view.title).not.toContain('commands')
    expect(view.titleAction?.text).toBeTruthy()
    expect(view.subtitle).toBe('')
  })

  it.each(['from data import (\n    left,\n    right\n)', 'from data import left, \\\n    right'])(
    'skips continued imports and preserves Python comparisons after %s',
    imports => {
      const view = run(`${imports}\nprint(left > right)`)

      expect(view.title).toContain('print(left > right)')
      expect(view.subtitle).toBe('')
    }
  )
})

describe('buildToolView browser_exec step label', () => {
  const bexec = (code: string) =>
    buildToolView(part({ args: { code }, result: undefined, toolName: 'browser_exec' }), '')

  it('uses the leading # comment as the title', () => {
    expect(bexec('# Searching Amazon for paper towels\nnew_tab("https://amazon.com")').title).toBe(
      'Searching Amazon for paper towels'
    )
  })

  it('falls back to the generic title when code has no leading comment', () => {
    const view = bexec('new_tab("https://amazon.com")')

    expect(view.title).not.toBe('')
    expect(view.title).not.toContain('new_tab')
  })

  it('truncates long labels and keeps the ellipsis', () => {
    const long = `# ${'x'.repeat(120)}`

    expect(bexec(long).title.length).toBeLessThanOrEqual(80)
    expect(bexec(long).title.endsWith('…')).toBe(true)
  })

  it('keeps the label after the result arrives', () => {
    const view = buildToolView(
      part({
        args: { code: '# Checking workspace persistence\nprint(1)' },
        result: { output: 'ok', success: true },
        toolName: 'browser_exec'
      }),
      ''
    )

    expect(view.title).toBe('Checking workspace persistence')
  })
})

describe('buildToolView web-search query', () => {
  it('keeps the query separate from structured search results', () => {
    const view = buildToolView(
      part({
        args: { query: 'Hermes Agent Desktop tool calls' },
        result: { web: [{ snippet: 'Desktop docs', title: 'Hermes docs', url: 'https://example.com/docs' }] },
        toolName: 'web_search'
      }),
      ''
    )

    expect(view.searchQuery).toBe('Hermes Agent Desktop tool calls')
    expect(view.searchHits).toEqual([
      { snippet: 'Desktop docs', title: 'Hermes docs', url: 'https://example.com/docs' }
    ])
  })
})

describe('buildToolView browser_navigate title', () => {
  it('shows failed title when navigate returns success=false', () => {
    const view = buildToolView(
      part({
        toolName: 'browser_navigate',
        args: { url: 'https://hermes-agent.nousresearch.com/docs' },
        result: { success: false, error: 'Command timed out after 60 seconds' }
      }),
      ''
    )

    expect(view.status).toBe('error')
    expect(view.title).toContain('hermes-agent.nousresearch.com/docs')
  })

  it('shows opened title on success', () => {
    const view = buildToolView(
      part({
        toolName: 'browser_navigate',
        args: { url: 'https://hermes-agent.nousresearch.com/docs' },
        result: { success: true, url: 'https://hermes-agent.nousresearch.com/docs', title: 'Docs' }
      }),
      ''
    )

    expect(view.status).toBe('success')
    expect(view.title).toContain('hermes-agent.nousresearch.com/docs')
  })
})

describe('buildToolView file edit diffs', () => {
  const patchDiff = '--- a/src/demo.ts\n+++ b/src/demo.ts\n@@ -1 +1 @@\n-old\n+new'

  it('reads inline_diff and diff fields from patch results', () => {
    expect(inlineDiffFromResult({ inline_diff: patchDiff })).toBe(patchDiff)
    expect(inlineDiffFromResult({ diff: patchDiff })).toBe(patchDiff)
  })

  it('suppresses raw patch args when a diff is available', () => {
    const view = buildToolView(
      part({
        args: { context: 'src/demo.ts', mode: 'replace', new_string: 'new', path: 'src/demo.ts' },
        result: { diff: patchDiff, success: true },
        toolName: 'patch'
      }),
      patchDiff
    )

    expect(view.title).toBe('demo.ts')
    expect(view.subtitle).toBe('src/demo.ts')
    expect(view.detail).toBe('')
    expect(view.inlineDiff).toBe(patchDiff)
  })

  it('shows path subtitle instead of patch args JSON while pending', () => {
    const view = buildToolView(
      part({
        args: { context: 'src/demo.ts', mode: 'replace', new_string: 'new', path: 'src/demo.ts' },
        result: undefined,
        toolName: 'patch'
      }),
      ''
    )

    expect(view.title).toBe('demo.ts')
    expect(view.subtitle).toBe('src/demo.ts')
    expect(view.detail).toBe('')
  })
})

describe('buildToolView title actions', () => {
  it('does not mark completed tool titles as pending actions', () => {
    const view = buildToolView(part({ args: { url: 'https://example.com/docs' }, toolName: 'web_extract' }), '')

    expect(view.title).toBe('Read example.com/docs')
    expect(view.titleAction).toBeUndefined()
  })

  it('uses the filename for completed read_file rows', () => {
    const view = buildToolView(
      part({ args: { path: './package.json' }, result: { content: '1|{"name":"demo"}' }, toolName: 'read_file' }),
      ''
    )

    expect(view.title).toBe('Read package.json')
    expect(view.subtitle).toBe('')
    expect(view.titleAction).toBeUndefined()
  })

  it('adds a compact line range to line-scoped read_file rows', () => {
    const view = buildToolView(
      part({
        args: { limit: 10, offset: 25, path: './src/main.ts' },
        result: { content: '25|function toggleDock() {\n26|  dock.classList.toggle("hidden");\n34|}' },
        toolName: 'read_file'
      }),
      ''
    )

    expect(view.title).toBe('Read main.ts L25-34')
    expect(view.subtitle).toBe('')
  })

  it('uses the requested positive offset/limit for read_file row line ranges', () => {
    const view = buildToolView(
      part({
        args: { limit: 5, offset: 1, path: './package.json' },
        result: {
          content:
            '1|{\n2|  "name": "bb-rainbows",\n3|  "private": true,\n4|  "version": "0.0.1",\n5|  "type": "module",\n6|  "description": "extra"'
        },
        toolName: 'read_file'
      }),
      ''
    )

    expect(view.title).toBe('Read package.json L1-5')
  })

  it('uses inherited backend context for live read_file rows', () => {
    const view = buildToolView(
      part({
        args: { context: 'package.json L1-5', path: './package.json' },
        result: undefined,
        toolName: 'read_file'
      }),
      ''
    )

    expect(view.title).toBe('Reading package.json L1-5')
    expect(view.titleAction).toEqual({ prefix: '', text: 'Reading', suffix: ' package.json L1-5' })
  })

  it('uses returned line numbers for negative-offset read_file rows', () => {
    const view = buildToolView(
      part({
        args: { limit: 2, offset: -2, path: './src/main.ts' },
        result: { content: '99|lastLine();\n100|done();' },
        toolName: 'read_file'
      }),
      ''
    )

    expect(view.title).toBe('Read main.ts L99-100')
  })

  it('renders compact terminal titles for session 20260624_231846_bdbd1e commands', () => {
    const rows = [
      [
        'cd /Users/brooklyn/www/bb-rainbows && pnpm run lint 2>&1 | tail -20; echo "lint_exit=${PIPESTATUS[0]}"',
        'Ran pnpm run lint'
      ],
      [
        'cd /Users/brooklyn/www/bb-rainbows && pnpm run build 2>&1 | tail -20; echo "build_exit=${PIPESTATUS[0]}"',
        'Ran pnpm run build'
      ],
      [
        'which node pnpm corepack; node -v; echo "---"; corepack --version 2>&1; echo "---pnpm via corepack---"; pnpm --version 2>&1 | tail -5',
        'Ran which node pnpm corepack + 3 commands'
      ],
      [
        'echo "--- proto pnpm direct ---"; ~/.proto/tools/node/24.11.0/bin/pnpm --version 2>&1 | tail -3; echo "--- proto node ---"; ls ~/.proto/tools/node/ 2>&1; echo "--- corepack cache ---"; ls ~/.cache/node/corepack/v1/pnpm/ 2>&1',
        'Ran ~/.proto/tools/node/24.11.0/bin/pnpm --version + 2 commands'
      ],
      [
        'cd /Users/brooklyn/www/bb-rainbows && COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack pnpm@10.20.0 --version 2>&1 | tail -3',
        'Ran COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack pnpm@10.20.0 --version'
      ],
      [
        'cd /Users/brooklyn/www/bb-rainbows && COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack use pnpm@10.20.0 2>&1 | tail -10; echo "exit=$?"',
        'Ran COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack use pnpm@10.20.0'
      ]
    ] as const

    for (const [command, expectedTitle] of rows) {
      const view = buildToolView(
        part({ args: { command }, result: { output: 'ok', exit_code: 0 }, toolName: 'terminal' }),
        ''
      )

      expect(view.title).toBe(expectedTitle)
    }
  })

  it('uses inherited backend context for live terminal rows', () => {
    const view = buildToolView(
      part({
        args: {
          command: 'cd /Users/brooklyn/www/bb-rainbows && pnpm run lint 2>&1 | tail -20',
          context: 'pnpm run lint'
        },
        result: undefined,
        toolName: 'terminal'
      }),
      ''
    )

    expect(view.title).toBe('Running pnpm run lint')
    expect(view.subtitle).toBe('')
    expect(view.titleAction).toEqual({ prefix: '', text: 'Running', suffix: ' pnpm run lint' })
  })

  it('never stutters the verb or echoes the command when the backend context is a phrased label', () => {
    // Older backends stamped tool.start with a *phrased* label
    // ("Running sleep 70 + 2 commands") rather than a raw arg preview, and the
    // desktop merges that into args.context. The row must still prepend its own
    // verb exactly once, show the real command in the `$` transcript, and not
    // repeat either string as detail.
    const command = 'sleep 70; echo "a"; echo "b"'

    const view = buildToolView(
      part({
        args: { command, context: 'Running sleep 70 + 2 commands' },
        result: { exit_code: 0 },
        toolName: 'terminal'
      }),
      ''
    )

    expect(view.title).toBe('Ran sleep 70 + 2 commands')
    expect(view.terminalCommand).toBe(command)
    expect(view.detail).toBe('')
  })

  it('does not double the action verb when the context already starts with it', () => {
    // A model-authored `context` that opens with the same verb the template
    // prepends ("Running grep …") otherwise renders as "Running Running grep …".
    const view = buildToolView(
      part({
        args: { context: 'Running grep -rn -i "bedrock" ~/.hermes/' },
        result: undefined,
        toolName: 'terminal'
      }),
      ''
    )

    expect(view.title.startsWith('Running Running')).toBe(false)
    expect(view.title).toBe('Running grep -rn -i "bedrock" ~/.hermes/')
    expect(view.titleAction).toEqual({
      prefix: '',
      text: 'Running',
      suffix: ' grep -rn -i "bedrock" ~/.hermes/'
    })
  })

  it('uses the runtime locale for title text and action placement', () => {
    setRuntimeI18nLocale('ja')

    const read = buildToolView(part({ args: { path: '/tmp/demo.txt' }, result: undefined, toolName: 'read_file' }), '')

    const web = buildToolView(
      part({ args: { url: 'https://example.com/docs' }, result: undefined, toolName: 'web_extract' }),
      ''
    )

    expect(read.title).toBe('demo.txt を読み取り中')
    expect(read.titleAction).toEqual({ prefix: 'demo.txt を', text: '読み取り中', suffix: '' })
    expect(web.title).toBe('example.com/docs を読み取り中')
    expect(web.titleAction).toEqual({ prefix: 'example.com/docs を', text: '読み取り中', suffix: '' })
  })
})

// Direct, and through the tool_call bridge (the gateway's present-tense label as toolName).
describe.each([
  ['session_search', 'Searching past sessions  recall: "tea"', 'Searching past chats', 'Searched past chats'],
  ['text_to_speech', 'Generating speech  Hello', 'Generating speech', 'Generated speech'],
  ['desktop_project', 'Desktop Project  create', 'Updating workspace', 'Updated workspace']
])('buildToolView titles of %s', (name, label, pending, done) => {
  it.each([
    ['direct', { toolName: name }],
    ['bridged', { innerToolName: name, labelPreview: '', toolName: label }]
  ])('reads as finished once it is (%s)', (_path, tool) => {
    const title = (result?: unknown) => buildToolView(part({ args: { query: 'tea' }, result, ...tool }), '').title

    expect(title()).toBe(pending)
    expect(title({ success: true })).toBe(done)
  })
})

it('a past-chat search that failed keeps its finished title, and a tool without titles its label', () => {
  const bridged = {
    args: { query: 'tea' },
    innerToolName: 'session_search',
    labelPreview: 'recall: "tea"',
    toolName: 'Searching past sessions  recall: "tea"'
  }

  const failed = buildToolView(part({ isError: true, result: { error: 'locked' }, ...bridged }), '')
  const found = buildToolView(part({ result: { count: 2, results: [{}, {}] }, ...bridged }), '')
  const plugin = buildToolView(part({ innerToolName: 'weather', result: {}, toolName: 'Weather  Oslo' }), '')

  expect(failed).toMatchObject({ status: 'error', title: 'Searched past chats' })
  expect(found.countLabel).toBe('2 results')
  expect(plugin.title).toBe('Weather  Oslo')
})

it('a memory write through the bridge that did not land never reads as saved', () => {
  const failed = { isError: true, result: { error: 'disk full', success: false } }
  const title = (tool: object) => buildToolView(part({ ...failed, ...tool }), '').title

  expect(title({ innerToolName: 'memory', labelPreview: '', toolName: 'Saving memory' })).toBe(title({ toolName: 'memory' }))
})

// #85132: Windows agents write `C:\\...` / UNC paths; those must get the same
// artifact preview tag a POSIX `/Users/...` path gets.
describe('Windows absolute preview targets', () => {
  it.each(['C:\\Users\\me\\report.html', 'D:/work/report.htm', '\\\\server\\share\\report.html'])(
    'tags a written %s as a previewable artifact',
    path => {
      const outcome = toolPreviewOutcome(
        part({ args: { content: '<h1>hi</h1>', path }, result: { bytes_written: 11 }, toolName: 'write_file' })
      )

      expect(outcome.previewTarget).toBe(path)
      expect(isPreviewableTarget(outcome.previewTarget)).toBe(true)
    }
  )

  it('keeps non-HTML Windows files out of the preview tag, like POSIX ones', () => {
    expect(isPreviewableTarget('C:\\Users\\me\\notes.txt')).toBe(isPreviewableTarget('/Users/me/notes.txt'))
    expect(isPreviewableTarget('C:\\Users\\me\\notes.txt')).toBe(false)
  })
})

describe('clampForDisplay', () => {
  it('passes short payloads through untouched', () => {
    expect(clampForDisplay('hello')).toBe('hello')
    expect(clampForDisplay('x'.repeat(MAX_TOOL_RENDER_CHARS))).toHaveLength(MAX_TOOL_RENDER_CHARS)
  })

  it('truncates oversized payloads and reports the omitted count', () => {
    const oversized = 'x'.repeat(MAX_TOOL_RENDER_CHARS + 5_000)
    const clamped = clampForDisplay(oversized)

    expect(clamped.length).toBeLessThan(oversized.length)
    expect(clamped.startsWith('x'.repeat(MAX_TOOL_RENDER_CHARS))).toBe(true)
    expect(clamped).toContain(`${new Intl.NumberFormat().format(5_000)} more characters truncated`)
  })
})

// A large tool result (e.g. a 100KB read_file during a `/learn` run) must not
// be serialized at full size — that JSON.stringify payload is what floods the
// renderer. buildToolView no longer prettyJson's every result eagerly; the
// web_search drilldown serializes lazily via prettyJson, which clamps.
describe('prettyJson caps serialized result size', () => {
  it('clamps an oversized result', () => {
    const huge = 'y'.repeat(MAX_TOOL_RENDER_CHARS * 3)
    const out = prettyJson({ content: huge })

    expect(out.length).toBeLessThanOrEqual(MAX_TOOL_RENDER_CHARS + 200)
    expect(out).toContain('truncated')
  })
})

describe('countDiffLineStats', () => {
  it('counts added and removed lines', () => {
    expect(countDiffLineStats(`--- a/x\n+++ b/x\n@@\n-old\n+new\n context\n+another`)).toEqual({ added: 2, removed: 1 })
  })

  it('counts a changed `-- comment` line, which reads like a file header', () => {
    const diff = `--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1,2 @@\n--- old note\n+-- new note\n SELECT 1;`

    expect(countDiffLineStats(diff)).toEqual({ added: 1, removed: 1 })
  })
})

describe('buildToolView result count badges', () => {
  it('leaves execute_code output sizes out of the count badge', () => {
    const view = buildToolView(
      part({
        args: { code: "print('a')\nprint('b')" },
        result: {
          stdout: 'a\nb\n',
          stdout_bytes_captured: 4,
          stdout_bytes_omitted: 0,
          stdout_bytes_total: 4,
          stdout_truncated: false
        },
        toolName: 'execute_code'
      }),
      ''
    )

    expect(view.countLabel).toBeUndefined()
  })

  it('keeps a real result count badge', () => {
    const view = buildToolView(
      part({
        args: { query: 'hermes' },
        result: { web: [{ title: 'Hermes docs', url: 'https://example.com/docs' }] },
        toolName: 'web_search'
      }),
      ''
    )

    expect(view.countLabel).toBe('1 result')
  })
})

describe('buildToolView memory status', () => {
  const memory = (overrides: Partial<Parameters<typeof part>[0]> = {}) =>
    buildToolView(part({ toolName: 'memory', ...overrides }), '')

  it('treats an explicit success payload as success even with isError', () => {
    const view = memory({
      isError: true,
      result: {
        success: true,
        entry_count: 13,
        message: 'Applied 1 operation(s).',
        duration_s: 0.003
      }
    })

    expect(view.status).toBe('success')
    expect(view.countLabel).toBe('13 entries')
    expect(view.subtitle).toBe('Applied 1 operation(s).')
  })

  it('uses soft warning copy for over-budget refusals, not "Saved"', () => {
    const view = memory({
      result: {
        success: false,
        error: 'Memory is full (2,200/2,200). Consolidate before adding more.'
      }
    })

    expect(view.status).toBe('warning')
    expect(view.subtitle).toContain('Memory is full')
  })
})

// The image card owns every successful generation; a refused or malformed
// result lands on the generic row, whose title must not claim a picture was
// made (#175987).
describe('buildToolView image_generate title', () => {
  const image = (overrides: Partial<Parameters<typeof part>[0]> = {}) =>
    buildToolView(part({ toolName: 'image_generate', ...overrides }), '')

  it('reads a refused generation as failed, never as done', () => {
    const failures = [
      { result: { error: 'OpenAI image generation failed: Error code: 401 - Incorrect API key provided' } },
      {
        result: JSON.stringify({
          error: 'OpenAI image generation failed: Error code: 401 - Incorrect API key provided'
        })
      },
      { isError: true, result: 'OpenAI image generation failed' }
    ]

    for (const failure of failures) {
      expect(image(failure)).toMatchObject({ status: 'error', title: 'Failed to generate image' })
      expect(image(failure).title).not.toBe('Generated image')
    }
  })

  it('keeps "Generated image" for a landed result', () => {
    expect(image({ result: { image_path: '/tmp/cat.png' } })).toMatchObject({
      status: 'success',
      title: 'Generated image'
    })
  })

  it('reads "Generating image" while the call is still out', () => {
    expect(image({ result: undefined })).toMatchObject({ status: 'running', title: 'Generating image' })
  })
})

// The delegate card asks `toolCallFailed` before it decides to list children,
// so the shapes the delegate tool answers with have to stay distinct here: a
// batch it rejected never dispatched, while a dispatched batch or a settled
// batch with a failed child must keep its card.
describe('toolCallFailed on delegate_task result shapes', () => {
  it('reads a whole-call rejection as failed', () => {
    expect(
      toolCallFailed({
        result: {
          error:
            "Task 0 goal contains an unexpanded template marker ('{http_code}'). Substitute the real value before calling delegate_task."
        }
      })
    ).toBe(true)
  })

  it('leaves a dispatched batch and its goals alone', () => {
    expect(
      toolCallFailed({
        result: { count: 2, goals: ['A', 'B'], mode: 'background', status: 'dispatched' }
      })
    ).toBe(false)
  })

  it('leaves a settled batch whose child failed alone', () => {
    expect(toolCallFailed({ result: { results: [{ status: 'failed', error: 'boom' }] } })).toBe(false)
  })
})

describe('connector call outcomes', () => {
  const failure = (code: string) =>
    part({
      isError: true,
      result: JSON.stringify({ error: { code, message: 'STOPPED: this call was sent.' } }),
      toolName: 'connectors__notion__UPDATE_PAGE'
    })

  // A lost reply may have run in the app: the row never paints it like a call that plainly failed.
  it('labels a call that may have run apart from one that failed', () => {
    const unknown = buildToolView(failure('OUTCOME_UNKNOWN'), '')
    const failed = buildToolView(failure('TOOL_NOT_ALLOWED'), '')

    expect([unknown.status, unknown.outcomeLabel]).toEqual(['warning', 'Outcome unknown'])
    expect(unknown.detail).toMatch(/^No answer came back, so this may already have happened/)
    // Hosted tools carry no read-only flag, so the check is asked for only when the call changes something.
    expect(unknown.detail).toMatch(/If it changes something there, check before trying again\./)
    expect([failed.status, failed.outcomeLabel]).toEqual(['error', undefined])
    expect(buildToolView(part({ result: { error: 'boom' }, toolName: 'terminal' }), '').outcomeLabel).toBeUndefined()
  })
})
