import { describe, expect, it } from 'vitest'

import { combineChangedFileDiffs } from '@/components/assistant-ui/thread/changed-files'
import { stripDiffFileHeaders as rendererStrip } from '@/components/chat/diff-lines'

import { stripDiffFileHeaders } from './diff-headers'

const body = '@@ -1 +1 @@\n-old\n+new'

describe('stripDiffFileHeaders', () => {
  it('drops the git and arrow file preamble up to the first hunk', () => {
    const diff = `diff --git a/x.ts b/x.ts\nindex 1..2 100644\na/x.ts → b/x.ts\n--- a/x.ts\n+++ b/x.ts\n${body}`

    expect(stripDiffFileHeaders(diff)).toBe(body)
  })

  it('keeps a diff that starts with content', () => {
    expect(stripDiffFileHeaders(body)).toBe(body)
  })

  it('is the one helper the renderer and the changed-files combiner share', () => {
    const second = `--- a/x.ts\n+++ b/x.ts\n@@ -2 +2 @@\n-b\n+c`

    expect(rendererStrip).toBe(stripDiffFileHeaders)
    expect(combineChangedFileDiffs([body, second])).toBe(`${body}\n${stripDiffFileHeaders(second)}`)
  })
})
