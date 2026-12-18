import { afterEach, describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import type { ReviewCommentOwner, ReviewCommentReader } from './review-comments'
import {
  $reviewFindings,
  $reviewFindingSelected,
  latestFindingsReply,
  loadReviewFindings,
  prepareReviewFindingFix,
  resetReviewFindings,
  selectReviewFinding
} from './review-findings'

const DIFF_V1 = [
  'diff --git a/src/app.ts b/src/app.ts',
  'index 1111111..2222222 100644',
  '--- a/src/app.ts',
  '+++ b/src/app.ts',
  '@@ -1,5 +1,7 @@',
  ' export function total(items) {',
  '-  return items.length',
  '+  let sum = 0',
  '+  for (const item of items) sum += item.price',
  '+  return sum',
  ' }',
  ' ',
  ' export const VERSION = 1'
].join('\n')

// The agent rewrote the loop the second finding names.
const DIFF_V2 = DIFF_V1.replace('2222222', '3333333').replace('item.price', 'item.cost')

const FINDINGS = {
  findings: [
    { severity: 'minor', title: 'Name the accumulator', path: 'src/app.ts', line: 2, explanation: 'sum reads as a verb' },
    {
      severity: 'major',
      title: 'Price can be undefined',
      path: 'src/app.ts',
      line: 3,
      explanation: 'Items without a price add NaN.'
    },
    { severity: 'critical', title: 'No tests cover total()', explanation: 'Add a unit test.' },
    { severity: 'minor', title: 'Untouched file', path: 'src/other.ts', line: 9, explanation: 'Not in this diff.' },
    { nope: true }
  ]
}

const reply = (text: string, id = 'm2'): ChatMessage =>
  ({ id, parts: [{ text, type: 'text' }], role: 'assistant' }) as unknown as ChatMessage

const REPLY_TEXT = `Review done.\n\n\`\`\`review-findings\n${JSON.stringify(FINDINGS)}\n\`\`\`\n`

function owner(chatId = 's1'): ReviewCommentOwner {
  return { branch: 'feat', chatId, cwd: '/repo', profile: 'default', scope: 'uncommitted', target: 'main' }
}

function reader(diffs: Record<string, null | string>, who: () => ReviewCommentOwner = () => owner()) {
  const reads: string[] = []

  const value: ReviewCommentReader = {
    owner: who,
    read: async path => {
      reads.push(path)

      return path in diffs ? diffs[path] : ''
    },
    target: 'main'
  }

  return { reads, value }
}

afterEach(resetReviewFindings)

describe('review findings beside changed lines', () => {
  it('locates findings on the current diff and keeps unlocated ones visible', async () => {
    const found = latestFindingsReply('main', [reply('earlier', 'm1'), reply(REPLY_TEXT)], {})

    expect(found?.id).toBe('m2')

    await loadReviewFindings(reader({ 'src/app.ts': DIFF_V1 }).value, found)

    const set = $reviewFindings.get()!

    expect(set.rejected).toBe(1)
    expect(set.findings.map(f => [f.title, Boolean(f.anchor)])).toEqual([
      ['Name the accumulator', true],
      ['Price can be undefined', true],
      ['No tests cover total()', false],
      ['Untouched file', false]
    ])
    expect(set.findings[1].anchor).toMatchObject({ line: 3, revision: '1111111..2222222', side: 'new' })
    expect(set.findings[1].diffRows).toEqual(['+  for (const item of items) sum += item.price'])
  })

  it('requests a fix for the selected finding only, re-checked against the current code', async () => {
    await loadReviewFindings(reader({ 'src/app.ts': DIFF_V1 }).value, { id: 'm2', text: REPLY_TEXT })

    // Opening findings selects nothing and prepares nothing.
    expect($reviewFindingSelected.get()).toBeNull()
    expect(await prepareReviewFindingFix(reader({ 'src/app.ts': DIFF_V1 }).value)).toBeNull()

    selectReviewFinding($reviewFindings.get()!.findings[1].id)

    const fix = await prepareReviewFindingFix(reader({ 'src/app.ts': DIFF_V1 }).value)

    expect(fix).toMatchObject({ target: 'main' })
    expect(fix && 'prompt' in fix && fix.prompt).toContain('[major] Price can be undefined')
    expect(fix && 'prompt' in fix && fix.prompt).toContain('src/app.ts:3 (new line)')
    expect(fix && 'prompt' in fix && fix.prompt).not.toContain('Name the accumulator')

    // The line changed under it: the request says the finding is outdated.
    const stale = await prepareReviewFindingFix(reader({ 'src/app.ts': DIFF_V2 }).value)

    expect(stale && 'prompt' in stale && stale.prompt).toContain('outdated')
  })

  it('never hands one chat’s findings to another chat', async () => {
    let who = owner('s1')

    await loadReviewFindings(reader({ 'src/app.ts': DIFF_V1 }, () => who).value, { id: 'm2', text: REPLY_TEXT })
    selectReviewFinding($reviewFindings.get()!.findings[2].id)
    who = owner('s2')

    expect(await prepareReviewFindingFix(reader({ 'src/app.ts': DIFF_V1 }, () => who).value)).toBeNull()
  })
})
