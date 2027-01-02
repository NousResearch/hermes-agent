import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'

import { expect, it, vi } from 'vitest'

import {
  type ChatMessage,
  chatMessageText,
  preserveLocalAssistantErrors,
  preserveLocalSystemNotices,
  reconcileLocalAssistantTimeline,
  textPart,
  toChatMessages
} from './index'

const row = (id: string, role: 'user' | 'assistant', text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role,
  parts: [textPart(text)],
  ...extra
})

it('reconciles only the represented failed tail, retaining its structured error and omitted segments', () => {
  const hydrated = toChatMessages([
    { role: 'user', content: 'read it', timestamp: 1 },
    {
      role: 'assistant',
      content: '',
      timestamp: 2,
      tool_calls: [{ id: 'call', function: { name: 'read_file', arguments: '{"path":"README.md"}' } }]
    },
    { role: 'tool', tool_call_id: 'call', tool_name: 'read_file', content: 'contents', timestamp: 3 },
    { role: 'assistant', content: 'Done.', timestamp: 4 }
  ])

  const storedAssistant = hydrated.find(message => message.role === 'assistant')!

  const failed = row('local-failure', 'assistant', 'Done.', {
    parts: storedAssistant.parts,
    error: 'connection lost after completion',
    errorSurface: { code: 'transport_lost', layer: 'streaming', retryable: true }
  })

  for (const id of [failed.id, storedAssistant.id]) {
    const merged = preserveLocalAssistantErrors(hydrated, [row('local-user', 'user', 'read it'), { ...failed, id }])
    expect(merged.filter(message => message.role === 'assistant')).toHaveLength(1)
    expect(merged.at(-1)).toMatchObject({
      id: storedAssistant.id,
      error: failed.error,
      errorSurface: failed.errorSurface,
      pending: false
    })
  }

  const user = row('user', 'user', 'read it')
  const earlier = row('earlier', 'assistant', 'Done.')
  const laterUser = row('later-user', 'user', 'read it')

  const cases: { name: string; stored: ChatMessage[]; local: ChatMessage[] }[] = [
    {
      name: 'omitted continuation',
      stored: [user, earlier],
      local: [user, earlier, row('hidden', 'user', 'Continue.', { hidden: true }), failed]
    },
    { name: 'older failed segment', stored: [user, earlier], local: [user, failed, earlier] },
    { name: 'repeated prompt', stored: [user, earlier], local: [user, earlier, laterUser, failed] },
    { name: 'older identical text', stored: [user, earlier, laterUser], local: [user, earlier, laterUser, failed] },
    {
      name: 'different attachments',
      stored: [{ ...user, attachmentRefs: ['a.png'] }, earlier],
      local: [{ ...user, attachmentRefs: ['b.png'] }, failed]
    },
    {
      name: 'different durable row',
      stored: [user, { ...earlier, rowId: 10 }],
      local: [user, { ...failed, rowId: 20 }]
    },
    {
      name: 'reused tool id across turns',
      stored: [user, storedAssistant, laterUser],
      local: [user, storedAssistant, laterUser, failed]
    }
  ]

  for (const fixture of cases) {
    const merged = preserveLocalAssistantErrors(fixture.stored, fixture.local)
    expect(merged.find(message => message.id === failed.id)?.error, fixture.name).toBe(failed.error)

    for (const stored of fixture.stored.filter(message => message.role === 'assistant')) {
      expect(merged.find(message => message.id === stored.id)?.error, fixture.name).toBeUndefined()
    }
  }

  const current = [user, row('earlier-live', 'assistant', 'First.'), failed]
  const stored = [user, row('earlier-stored', 'assistant', 'First.'), earlier]
  const merged = preserveLocalAssistantErrors(stored, current)
  expect(merged.map(message => message.id)).toEqual(stored.map(message => message.id))
  expect(merged.at(-1)).toMatchObject({ error: failed.error, errorSurface: failed.errorSurface })
})

const turnLabels = (messages: ChatMessage[]) => messages.map(message => `${message.role}:${chatMessageText(message)}`)

it('drops a local errored turn the refreshed transcript already stored under new ids', () => {
  const stored = [
    row('s1', 'user', 'old q', { rowId: 1 }),
    row('s2', 'assistant', 'old a', { rowId: 2 }),
    row('s3', 'user', 'new q', { rowId: 3 }),
    row('s4', 'assistant', 'new a', { rowId: 4 })
  ]

  const current = [
    row('user-1-x', 'user', 'old q'),
    row('assistant-stream-1-0', 'assistant', 'old a', { error: 'boom' }),
    row('s3', 'user', 'new q'),
    row('s4', 'assistant', 'new a')
  ]

  expect(turnLabels(preserveLocalAssistantErrors(stored, current))).toEqual(turnLabels(stored))
})

it('keeps an unstored errored turn at its original position instead of after newer turns', () => {
  const stored = [
    row('s1', 'user', 'first q'),
    row('s2', 'assistant', 'first a'),
    row('s3', 'user', 'later q'),
    row('s4', 'assistant', 'later a')
  ]

  const current = [
    row('s1', 'user', 'first q'),
    row('s2', 'assistant', 'first a'),
    row('user-9-x', 'user', 'failed q'),
    row('assistant-stream-9-0', 'assistant', '', { error: 'boom' }),
    row('s3', 'user', 'later q'),
    row('s4', 'assistant', 'later a')
  ]

  expect(turnLabels(preserveLocalAssistantErrors(stored, current))).toEqual([
    'user:first q',
    'assistant:first a',
    'user:failed q',
    'assistant:',
    'user:later q',
    'assistant:later a'
  ])
})

it('returns a preserved failed turn to its timeline position once the conversation moved on (#118002)', () => {
  const firstUser = row('u1', 'user', 'summarize the log')
  const firstReply = row('a1', 'assistant', 'Done.')
  const retriedPrompt = row('u2', 'user', 'retry the deploy')
  const retriedReply = row('a2', 'assistant', 'Deployed.')
  const failedPrompt = row('u0', 'user', 'retry the deploy')
  const failed = row('local-failure', 'assistant', 'connection lost', { error: 'upstream timeout' })

  const merged = preserveLocalAssistantErrors(
    [firstUser, firstReply, retriedPrompt, retriedReply],
    [firstUser, firstReply, failedPrompt, failed, retriedPrompt, retriedReply]
  )

  expect(merged.map(message => message.id)).toEqual(['u1', 'a1', 'local-failure', 'u2', 'a2'])
  expect(merged.find(message => message.id === failed.id)).toMatchObject({
    error: failed.error,
    pending: false
  })
})

it('keeps a failed tail at the end while its re-submitted prompt is still local-only', () => {
  const firstUser = row('u1', 'user', 'summarize the log')
  const firstReply = row('a1', 'assistant', 'Done.')
  const failedPrompt = row('u0', 'user', 'retry the deploy')
  const failed = row('local-failure', 'assistant', 'connection lost', { error: 'upstream timeout' })
  const optimisticRetry = row('optimistic-retry', 'user', 'retry the deploy')

  const merged = preserveLocalAssistantErrors(
    [firstUser, firstReply],
    [firstUser, firstReply, failedPrompt, failed, optimisticRetry]
  )

  expect(merged.map(message => message.id)).toEqual(['u1', 'a1', 'u0', 'local-failure'])
})

it('does not re-append a failed turn whose prompt hydration carries under a new id (#119326)', () => {
  // The backend rewrote the stored prompt (attachment suffix), so only its
  // durable rowId still ties it to the local optimistic row.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'hi', { rowId: 1 }),
      row('9-1-assistant', 'assistant', 'hello', { rowId: 2 }),
      row('9-2-user', 'user', 'look\n\n[image attached]', { rowId: 3 }),
      row('9-3-user', 'user', 'newer', { rowId: 5 }),
      row('9-4-assistant', 'assistant', 'reply', { rowId: 6 })
    ],
    [
      row('1-0-user', 'user', 'hi', { rowId: 1 }),
      row('1-1-assistant', 'assistant', 'hello', { rowId: 2 }),
      row('user-look', 'user', 'look', { rowId: 3 }),
      row('local-failure', 'assistant', '', { error: 'upstream timeout' }),
      row('user-newer', 'user', 'newer', { rowId: 5 }),
      row('assistant-stream-reply', 'assistant', 'reply', { rowId: 6 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual([
    '9-0-user',
    '9-1-assistant',
    '9-2-user',
    'local-failure',
    '9-3-user',
    '9-4-assistant'
  ])
})

it('moves a local error onto the durable row it already represents (#119326)', () => {
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'look\n\n[image attached]', { rowId: 3 }),
      row('9-1-assistant', 'assistant', 'partial', { rowId: 4 })
    ],
    [
      row('user-look', 'user', 'look', { rowId: 3 }),
      row('assistant-stream-x', 'assistant', 'partial', { error: 'upstream timeout', rowId: 4 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant'])
  expect(merged[1]).toMatchObject({ error: 'upstream timeout', pending: false })
})

it('does not re-append a rowId-less pasted-attachment prompt rewritten by the backend (#120978)', () => {
  // The pasted clipboard image has no rowId on the optimistic local row, and
  // the durable prompt is rewritten to marker lines + an injected
  // memory-context block, so no exact text/refs compare can tie them.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'first', { rowId: 1 }),
      row('9-1-assistant', 'assistant', 'first answer', { rowId: 2 }),
      row('9-2-user', 'user', 'unable to publish\n\n[Image attached at: C:\\img\\shot.png]\n[screenshot]', { rowId: 3 })
    ],
    [
      row('1-0-user', 'user', 'first', { rowId: 1 }),
      row('1-1-assistant', 'assistant', 'first answer', { rowId: 2 }),
      row('user-1790168309-ab12cd', 'user', 'unable to publish', {
        attachmentRefs: ['data:image/png;base64,AAAA']
      })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant', '9-2-user'])
})

it('folds a preserved attachment error onto the durable reply via the tolerant caption (#120978)', () => {
  // The errored assistant's hydrated row exists, but neither it nor the user
  // row can be matched by rowId (the local pair carries none) — the tolerant
  // caption match must fold the error onto the durable reply and drop the
  // optimistic pair instead of preserving both at the tail.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'unable to publish\n\n[Image attached at: C:\\img\\shot.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'partial', { rowId: 18715 }),
      row('9-2-user', 'user', 'later question', { rowId: 18817 }),
      row('9-3-assistant', 'assistant', 'later answer', { rowId: 18822 })
    ],
    [
      row('user-1790168309-ab12cd', 'user', 'unable to publish', {
        attachmentRefs: ['data:image/png;base64,AAAA']
      }),
      row('assistant-stream-deadbeef', 'assistant', 'partial', { error: 'upstream timeout' }),
      row('9-2-user', 'user', 'later question', { rowId: 18817 }),
      row('9-3-assistant', 'assistant', 'later answer', { rowId: 18822 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant', '9-2-user', '9-3-assistant'])
  expect(merged[1]).toMatchObject({ error: 'upstream timeout', pending: false })
})

it('never tolerance-matches a plain repeated prompt without attachment evidence (#120978)', () => {
  // Gating: the stored row carries rewrite markers but the local repeat is a
  // bare caption with no refs — a genuine repeat must survive.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'unable to publish\n\n[Image attached at: C:\\img\\shot.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'stored reply', { rowId: 18712 })
    ],
    [
      row('1-0-user', 'user', 'earlier', { rowId: 100 }),
      row('1-1-assistant', 'assistant', 'earlier answer', { rowId: 101 }),
      row('user-repeat', 'user', 'unable to publish'),
      row('assistant-stream-x', 'assistant', 'stored reply', { error: 'upstream timeout' })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant', 'user-repeat', 'assistant-stream-x'])
})

it('never folds a captionless attachment error onto another paste\u2019s reply (#120978)', () => {
  // A captionless paste strips to the empty caption on both sides, and empty
  // cannot identify a turn: two markers-only stored rows would compare equal
  // against ANY captionless local row, so findIndex could fold an error raised
  // on the first paste onto the first settled reply after the SECOND paste.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', '[Image attached at: /tmp/first.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'first answer', { rowId: 18712 }),
      row('9-2-user', 'user', '[Image attached at: /tmp/second.png]', { rowId: 18811 }),
      row('9-3-assistant', 'assistant', 'second answer', { rowId: 18812 })
    ],
    [
      row('9-2-user', 'user', '[Image attached at: /tmp/second.png]', { rowId: 18811 }),
      row('9-3-assistant', 'assistant', 'second answer', { rowId: 18812 }),
      row('user-paste-1', 'user', '', {
        attachmentRefs: ['data:image/png;base64,AAAA']
      }),
      row('assistant-stream-x', 'assistant', 'never stored anywhere', { error: 'upstream timeout' })
    ]
  )

  // The errored turn cannot be pinned to a durable reply: it must survive
  // locally instead of stealing the second paste's settled reply.
  expect(merged.map(message => message.id)).toEqual([
    '9-0-user',
    '9-1-assistant',
    '9-2-user',
    '9-3-assistant',
    'user-paste-1',
    'assistant-stream-x'
  ])
  expect(merged.find(message => message.id === '9-1-assistant')?.error).toBeUndefined()
  expect(merged.find(message => message.id === '9-3-assistant')?.error).toBeUndefined()
  expect(merged.find(message => message.id === 'assistant-stream-x')?.error).toBe('upstream timeout')
})

it('folds a repeated-caption attachment error onto its own paste\u2019s reply, not the earlier one (#122079)', () => {
  // Two pastes of the same captioned screenshot are indistinguishable by
  // tolerant caption alone — the marker paths that separate them strip out of
  // the compare — so a first-match fold stamps the SECOND paste's error onto
  // the FIRST paste's settled reply. The errored turn must pair with the
  // stored row at the same position: the n-th local captioned paste folds
  // onto the n-th stored one.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'run the migration\n\n[Image attached at: /tmp/first.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'first answer', { rowId: 18712 }),
      row('9-2-user', 'user', 'run the migration\n\n[Image attached at: /tmp/second.png]', { rowId: 18811 }),
      row('9-3-assistant', 'assistant', 'second answer', { rowId: 18812 })
    ],
    [
      row('9-0-user', 'user', 'run the migration\n\n[Image attached at: /tmp/first.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'first answer', { rowId: 18712 }),
      row('user-paste-2', 'user', 'run the migration', {
        attachmentRefs: ['data:image/png;base64,AAAA']
      }),
      row('assistant-stream-x', 'assistant', 'never stored anywhere', { error: 'upstream timeout' })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant', '9-2-user', '9-3-assistant'])
  expect(merged.find(message => message.id === '9-1-assistant')?.error).toBeUndefined()
  expect(merged.find(message => message.id === '9-3-assistant')?.error).toBe('upstream timeout')
})

it('keeps a repeated-caption attachment error local when its prompt never committed (#122079)', () => {
  // The first paste committed and settled; the second paste errored before
  // its prompt was saved. The tail user row of the refreshed page is the
  // FIRST paste — same tolerant caption, different turn — so neither the
  // error fold nor the tail prompt match may claim it: the failed pair
  // survives locally and the first paste's settled reply stays clean.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'run the migration\n\n[Image attached at: /tmp/first.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'first answer', { rowId: 18712 })
    ],
    [
      row('9-0-user', 'user', 'run the migration\n\n[Image attached at: /tmp/first.png]', { rowId: 18711 }),
      row('9-1-assistant', 'assistant', 'first answer', { rowId: 18712 }),
      row('user-paste-2', 'user', 'run the migration', {
        attachmentRefs: ['data:image/png;base64,AAAA']
      }),
      row('assistant-stream-x', 'assistant', 'never stored anywhere', { error: 'upstream timeout' })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant', 'user-paste-2', 'assistant-stream-x'])
  expect(merged.find(message => message.id === '9-1-assistant')?.error).toBeUndefined()
  expect(merged.find(message => message.id === 'assistant-stream-x')?.error).toBe('upstream timeout')
})

it('splices an older-rowId preserved run in front of the first newer hydrated row (#120978)', () => {
  // The windowed hydrated page starts past the failed turn; the kept pair
  // (user 210 + errored assistant 211) must land ABOVE the newer turn, not
  // below it.
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'newer question', { rowId: 220 }),
      row('9-1-assistant', 'assistant', 'newer answer', { rowId: 221 })
    ],
    [
      row('user-210', 'user', 'older question', { rowId: 210 }),
      row('assistant-stream-211', 'assistant', 'older partial', { rowId: 211, error: 'upstream timeout' }),
      row('9-0-user', 'user', 'newer question', { rowId: 220 }),
      row('9-1-assistant', 'assistant', 'newer answer', { rowId: 221 })
    ]
  )

  expect(merged.map(message => message.rowId)).toEqual([210, 211, 220, 221])
  expect(merged[1]).toMatchObject({ error: 'upstream timeout', pending: false })
})

it('keeps a rowId-less preserved run in front of the newer turn that followed it instead of appending it at the tail', () => {
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'newer question', { rowId: 220 }),
      row('9-1-assistant', 'assistant', 'newer answer', { rowId: 221 })
    ],
    [
      row('user-no-row', 'user', 'older question'),
      row('assistant-stream-x', 'assistant', 'older partial', { error: 'upstream timeout' }),
      row('9-0-user', 'user', 'newer question', { rowId: 220 }),
      row('9-1-assistant', 'assistant', 'newer answer', { rowId: 221 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['user-no-row', 'assistant-stream-x', '9-0-user', '9-1-assistant'])
})

it('keeps a trailing rowId-less preserved run at the end when no newer turn followed it', () => {
  const merged = preserveLocalAssistantErrors(
    [
      row('9-0-user', 'user', 'stored question', { rowId: 220 }),
      row('9-1-assistant', 'assistant', 'stored answer', { rowId: 221 })
    ],
    [
      row('user-no-row', 'user', 'fresh failed question'),
      row('assistant-stream-x', 'assistant', 'fresh partial', { error: 'upstream timeout' })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['9-0-user', '9-1-assistant', 'user-no-row', 'assistant-stream-x'])
})

it('drops an older unpersisted error once compaction replaces the turns that followed it', () => {
  // Reproduces a session auto-reset error (rowId-less, unpersisted) followed by
  // newer turns in the fresh session, and then an in-place compaction that
  // rewrites those turns into a summary + fresh rows. Neither refresh may
  // teleport the stale error below the newest reply.
  const staleResetError = row('assistant-stream-reset', 'assistant', 'Session auto-reset', {
    error: 'This conversation has grown too long'
  })

  const afterReset = preserveLocalAssistantErrors(
    [
      row('u-fresh-1', 'user', 'apply LC-2', { rowId: 36138 }),
      row('a-fresh-1', 'assistant', 'Applied LC-2.', { rowId: 37684 })
    ],
    [
      row('u-old', 'user', 'earlier turn', { rowId: 36100 }),
      row('a-old', 'assistant', 'earlier reply', { rowId: 36108 }),
      staleResetError,
      row('u-fresh-1', 'user', 'apply LC-2', { rowId: 36138 }),
      row('a-fresh-1', 'assistant', 'Applied LC-2.', { rowId: 37684 })
    ]
  )

  expect(afterReset.map(message => message.id)).toEqual(['assistant-stream-reset', 'u-fresh-1', 'a-fresh-1'])

  const afterCompaction = preserveLocalAssistantErrors(
    [
      row('u-summary', 'user', '[CONTEXT COMPACTION]', { rowId: 37691 }),
      row('u-recent', 'user', 'Open it.', { rowId: 37695 }),
      row('a-recent', 'assistant', 'Opened.', { rowId: 37698 })
    ],
    [
      ...afterReset,
      row('u-before-compact', 'user', 'Open it.', { rowId: 37685 }),
      row('a-before-compact', 'assistant', 'Opened.', { rowId: 37690 })
    ]
  )

  expect(afterCompaction.map(message => message.id)).toEqual(['u-summary', 'u-recent', 'a-recent'])
  expect(afterCompaction.some(message => message.error)).toBe(false)
})

it('drops an unpersisted error followed by dropped durable turns when a later turn still survives', () => {
  const merged = preserveLocalAssistantErrors(
    [
      row('u-summary', 'user', '[CONTEXT COMPACTION]', { rowId: 300 }),
      row('u-kept', 'user', 'latest question', { rowId: 250 }),
      row('a-kept', 'assistant', 'latest answer', { rowId: 251 })
    ],
    [
      row('u-old', 'user', 'old q', { rowId: 100 }),
      row('a-old', 'assistant', 'old a', { rowId: 101 }),
      row('assistant-err-old', 'assistant', '', { error: 'context_overflow' }),
      row('u-mid', 'user', 'mid q', { rowId: 200 }),
      row('a-mid', 'assistant', 'mid a', { rowId: 201 }),
      row('u-kept', 'user', 'latest question', { rowId: 250 }),
      row('a-kept', 'assistant', 'latest answer', { rowId: 251 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['u-summary', 'u-kept', 'a-kept'])
})

it('drops an earlier orphaned error without dropping a newer error that still precedes a surviving turn', () => {
  const merged = preserveLocalAssistantErrors(
    [
      row('u-kept', 'user', 'latest question', { rowId: 250 }),
      row('a-kept', 'assistant', 'latest answer', { rowId: 251 })
    ],
    [
      row('assistant-err-orphaned', 'assistant', '', { error: 'stale error' }),
      row('u-dropped', 'user', 'dropped q', { rowId: 200 }),
      row('a-dropped', 'assistant', 'dropped a', { rowId: 201 }),
      row('assistant-err-recent', 'assistant', '', { error: 'recent error' }),
      row('u-kept', 'user', 'latest question', { rowId: 250 }),
      row('a-kept', 'assistant', 'latest answer', { rowId: 251 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['assistant-err-recent', 'u-kept', 'a-kept'])
})

it('drops an unpersisted error when rewind removes the durable turns that followed it', () => {
  const merged = preserveLocalAssistantErrors(
    [row('u1', 'user', 'first q', { rowId: 10 }), row('a1', 'assistant', 'first a', { rowId: 11 })],
    [
      row('u1', 'user', 'first q', { rowId: 10 }),
      row('a1', 'assistant', 'first a', { rowId: 11 }),
      row('assistant-err', 'assistant', '', { error: 'upstream timeout' }),
      row('u2', 'user', 'rewound q', { rowId: 12 }),
      row('a2', 'assistant', 'rewound a', { rowId: 13 })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['u1', 'a1'])
})

it('anchors a fresh failed tail after its newly persisted prompt when ids differ', () => {
  const merged = preserveLocalAssistantErrors(
    [
      row('u1', 'user', 'first q', { rowId: 10 }),
      row('a1', 'assistant', 'first a', { rowId: 11 }),
      row('u2-stored', 'user', 'second q', { rowId: 12 })
    ],
    [
      row('u1', 'user', 'first q', { rowId: 10 }),
      row('a1', 'assistant', 'first a', { rowId: 11 }),
      row('user-opt-2', 'user', 'second q'),
      row('assistant-stream-2', 'assistant', 'partial answer', { error: 'upstream timeout' })
    ]
  )

  expect(merged.map(message => message.id)).toEqual(['u1', 'a1', 'u2-stored', 'assistant-stream-2'])
})

// #126422: the fallback-switch notice is a client-local `system` row the
// stored page cannot carry; the post-turn refresh rebuilds from stored rows
// and must re-graft it instead of silently dropping it.
it('preserveLocalSystemNotices re-grafts trailing client-local system notices', () => {
  const notice: ChatMessage = {
    id: 'fallback-switch-1234',
    parts: [textPart('Model fallback: using xiaomi/mimo via nous.')],
    role: 'system',
    timestamp: 1234
  }

  const refreshed = [row('s1', 'user', 'prompt'), row('s2', 'assistant', 'reply')]

  const preserved = preserveLocalSystemNotices(refreshed, [...refreshed, notice])

  expect(preserved.at(-1)?.id).toBe('fallback-switch-1234')
})

it('preserveLocalSystemNotices does not duplicate a notice the page already carries', () => {
  const notice: ChatMessage = {
    id: 'fallback-switch-1234',
    parts: [textPart('Model fallback: using xiaomi/mimo via nous.')],
    role: 'system',
    timestamp: 1234
  }

  const refreshed = [
    row('s1', 'user', 'prompt'),
    row('s2', 'assistant', 'reply'),
    { ...notice, id: 'fallback-switch-5678' }
  ]

  const preserved = preserveLocalSystemNotices(refreshed, [...refreshed, { ...notice, id: 'other' }])
  expect(preserved).toBe(refreshed)
})

it.each([
  ['no failed-turn boundary row', false],
  ['the failed-turn boundary row', true]
])('a failed onboarding beat shows its answer and error card once when the refresh carries %s', (_label, boundary) => {
  const callId = 'call_setup_beat_name'
  const answer = { beat: 'name', answer: { name: 'Austin' }, next: 'theme' }
  const errorSurface = { code: 'rate_limit', layer: 'provider', retryable: true } as const

  const stored = toChatMessages([
    { role: 'user', content: 'opening', timestamp: 1, display_kind: 'hidden' },
    {
      role: 'assistant',
      content: 'Hi!',
      timestamp: 2,
      tool_calls: [{ id: callId, function: { name: 'setup_beat', arguments: '{"beat":"name"}' } }]
    },
    { role: 'tool', tool_call_id: callId, tool_name: 'setup_beat', content: JSON.stringify(answer), timestamp: 3 },
    ...(boundary
      ? [
          {
            role: 'assistant' as const,
            content: 'This turn did not complete.',
            timestamp: 4,
            display_kind: 'failed_turn',
            display_metadata: { error: 'rate limited', error_surface: errorSurface }
          }
        ]
      : [])
  ])

  const local: ChatMessage[] = [
    row('user-opening', 'user', 'opening', { hidden: true, timestamp: 1 }),
    row('assistant-interim', 'assistant', 'Hi!', { interim: true, timestamp: 2 }),
    {
      id: 'assistant-stream',
      role: 'assistant',
      error: 'rate limited',
      errorSurface,
      timestamp: 3,
      parts: [
        {
          type: 'tool-call',
          toolCallId: callId,
          toolName: 'setup_beat',
          args: { beat: 'name' },
          argsText: '{"beat":"name"}',
          result: answer
        }
      ]
    }
  ]

  const merged = preserveLocalAssistantErrors(stored, local)

  const beatRows = merged.filter(message =>
    message.parts.some(part => part.type === 'tool-call' && part.toolCallId === callId)
  )

  const errorCards = merged.filter(message => message.error)

  expect(beatRows).toHaveLength(1)
  expect(chatMessageText(beatRows[0])).toBe('Hi!')
  expect(errorCards).toHaveLength(1)
  expect(errorCards[0]).toMatchObject({ error: 'rate limited', errorSurface: { code: 'rate_limit' } })
})

it('keeps settled message and part identity when reconciliation has nothing to merge', () => {
  const live = [row('u1', 'user', 'hi'), row('a1', 'assistant', 'hello')]
  const hydrated = [row('u1', 'user', 'hi'), row('a1', 'assistant', 'hello')]

  const merged = preserveLocalAssistantErrors(hydrated, live)

  // The streamed path republishes every row through this reconciler; allocating
  // fresh settled objects here defeats the runtime repository's identity cache.
  expect(merged[1]).toBe(hydrated[1])
  expect(merged[1].parts[0]).toBe(hydrated[1].parts[0])
})

it('derives the message completion stamp from its parts even when the view holds the same row', () => {
  // Hydration stamps a folded tool bubble on its tool part only. The view and
  // the cache share that row object after a thread load, and later flushes
  // must still lift the part stamp onto the message.
  const toolBubble: ChatMessage = {
    id: 'a1',
    parts: [
      {
        completedAt: 105,
        timestamp: 101,
        toolCallId: 'c1',
        toolName: 'read_file',
        type: 'tool-call'
      } as ChatMessage['parts'][number]
    ],
    role: 'assistant',
    timestamp: 101
  }

  const transcript = [row('u1', 'user', 'hi'), toolBubble]
  const merged = preserveLocalAssistantErrors(transcript, transcript)

  expect(merged[1].completedAt).toBe(105)
  expect(preserveLocalAssistantErrors(transcript, merged)[1]).toBe(merged[1])
})

it('does not keep earlier streamed snapshots of a reply alive', async () => {
  // Each live flush folds the new tail row against the view's previous one. The
  // fold memo must not hold that previous row strongly, or every snapshot of a
  // streamed reply stays reachable from the settled row for the session's life.
  setFlagsFromString('--expose-gc')
  const gc = runInNewContext('gc') as () => void
  const user = row('u1', 'user', 'hi')
  let view: ChatMessage[] = [user]
  let first: null | WeakRef<ChatMessage> = null
  let text = ''

  for (let delta = 0; delta < 50; delta += 1) {
    text += 'token '
    const tail = row('a1', 'assistant', text, { pending: true })
    first ??= new WeakRef(tail)
    view = reconcileLocalAssistantTimeline([user, tail], view)
  }

  for (let pass = 0; pass < 3; pass += 1) {
    gc()
    await new Promise(resolve => setTimeout(resolve, 0))
  }

  expect(first?.deref()).toBeUndefined()
  expect(view[1].parts[0]).toMatchObject({ text })
})

it('carries a local full tool result only into the turn that produced it, never a newer turn reusing its call id', () => {
  const preview = { content_bytes: 9000, content_chars: 9000, content_truncated: true }

  // An empty narration hydrates a tool-only bubble with no rowId (paired by its
  // user turn); a narrated turn is a durable assistant row (paired by rowId).
  const turn = (first: number, prompt: string, narration: string, output: string, extra: object = {}) => [
    { content: prompt, id: first, role: 'user', timestamp: first },
    {
      content: narration,
      id: first + 1,
      role: 'assistant',
      timestamp: first + 1,
      tool_calls: [{ function: { arguments: '{"command":"ls"}', name: 'terminal' }, id: 'call_0', type: 'function' }]
    },
    {
      content: JSON.stringify({ exit_code: 0, output }),
      id: first + 2,
      role: 'tool',
      timestamp: first + 2,
      tool_call_id: 'call_0',
      tool_name: 'terminal',
      ...extra
    }
  ]

  const toolResult = (message: ChatMessage | undefined) =>
    message?.parts.find(part => part.type === 'tool-call') as
      | { result?: { output?: string }; resultTruncated?: boolean }
      | undefined

  const assistants = (messages: ChatMessage[]) => messages.filter(message => message.role === 'assistant')

  for (const narration of ['', 'Listing files.']) {
    const hydrated = () => toChatMessages(turn(1, 'first', narration, 'FIRST_FULL') as never)

    const live = () =>
      hydrated().map(message =>
        message.role === 'assistant' ? { ...message, id: 'live-assistant', rowId: undefined } : message
      )

    const optimistic = () =>
      live().map(message =>
        message.role === 'user' ? { ...message, id: 'optimistic-user', rowId: undefined } : message
      )

    for (const local of [hydrated, live, optimistic]) {
      const sameTurn = toChatMessages(turn(1, 'first', narration, 'FIRST_PREVIEW', preview) as never)
      const kept = assistants(reconcileLocalAssistantTimeline(sameTurn, local()))
      expect(toolResult(kept[0])?.result?.output).toBe('FIRST_FULL')

      const newerTurn = toChatMessages([
        ...turn(1, 'first', narration, 'FIRST_PREVIEW', preview),
        ...turn(4, 'second', narration, 'SECOND_PREVIEW', preview)
      ] as never)

      const merged = assistants(reconcileLocalAssistantTimeline(newerTurn, local()))
      expect(toolResult(merged[1])?.result?.output).toBe('SECOND_PREVIEW')
      expect(toolResult(merged[1])?.resultTruncated).toBe(true)
    }

    // A refresh that lands before a repeated prompt's turn is stored pairs the
    // earlier stored turn with the live one through the reused call id; the
    // optimistic prompt matches the earlier prompt's text, but that stored row
    // is already the hydrated local turn's.
    const repeated = [
      ...toChatMessages(turn(1, 'again', narration, 'FIRST_PREVIEW', preview) as never),
      ...toChatMessages(turn(4, 'again', narration, 'SECOND_FULL') as never).map(message =>
        message.role === 'user'
          ? { ...message, id: 'optimistic-user', rowId: undefined }
          : { ...message, id: 'live-assistant', rowId: undefined }
      )
    ]

    const stale = toChatMessages(turn(1, 'again', narration, 'FIRST_PREVIEW', preview) as never)
    const earlier = assistants(reconcileLocalAssistantTimeline(stale, repeated))
    expect(toolResult(earlier[0])?.result?.output).toBe('FIRST_PREVIEW')
    expect(toolResult(earlier[0])?.resultTruncated).toBe(true)

    // The other way round: the local view holds only the optimistic first turn
    // and the refresh brings two identical prompts. Neither stored prompt is
    // held locally, so the text alone can't say which turn is the local one.
    const onlyFirst = toChatMessages(turn(1, 'again', narration, 'FIRST_FULL') as never).map(message =>
      message.role === 'user'
        ? { ...message, id: 'optimistic-user', rowId: undefined }
        : { ...message, id: 'live-assistant', rowId: undefined }
    )

    const both = toChatMessages([
      ...turn(1, 'again', narration, 'FIRST_PREVIEW', preview),
      ...turn(4, 'again', narration, 'SECOND_PREVIEW', preview)
    ] as never)

    const refreshed = assistants(reconcileLocalAssistantTimeline(both, onlyFirst))
    expect(toolResult(refreshed[1])?.result?.output).toBe('SECOND_PREVIEW')
    expect(toolResult(refreshed[1])?.resultTruncated).toBe(true)
  }
})

it('skips whitespace normalization on a growing text tail when no local part improves timing', () => {
  const local = [row('a1', 'assistant', 'hello   world', { pending: true, timestamp: 100 })]
  const next = [row('a1', 'assistant', 'hello   world more tokens', { pending: true, timestamp: 100 })]

  const replaceSpy = vi.spyOn(String.prototype, 'replace')
  try {
    const merged = reconcileLocalAssistantTimeline(next, local)
    expect(merged[0]).toBe(next[0])
    expect(replaceSpy).not.toHaveBeenCalled()
  } finally {
    replaceSpy.mockRestore()
  }

  // Still matches whitespace-equivalent text and copies an earlier timestamp or later completedAt.
  const localTimed: ChatMessage[] = [
    { id: 'a2', role: 'assistant', parts: [{ ...textPart('foo   bar'), completedAt: 500, timestamp: 50 }] }
  ]
  const storedUntimed: ChatMessage[] = [
    { id: 'a2', role: 'assistant', parts: [{ ...textPart('foo bar'), timestamp: 200 }] }
  ]
  const mergedTimed = reconcileLocalAssistantTimeline(storedUntimed, localTimed)
  expect(mergedTimed[0].parts[0].timestamp).toBe(50)
  expect(mergedTimed[0].parts[0].completedAt).toBe(500)

  // Invalid stored boundaries (0 / NaN) still match and normalize against a local part of the same kind,
  // while many non-improving parts stay on the fast path without calling String.prototype.replace.
  const localInvalid: ChatMessage[] = [
    { id: 'a3', role: 'assistant', parts: [{ ...textPart('keep   me'), timestamp: undefined }] }
  ]
  const storedZero: ChatMessage[] = [{ id: 'a3', role: 'assistant', parts: [{ ...textPart('keep me'), timestamp: 0 }] }]
  const mergedZero = reconcileLocalAssistantTimeline(storedZero, localInvalid)
  expect(mergedZero[0].parts[0].timestamp).toBeUndefined()

  const manyStored: ChatMessage[] = [
    {
      completedAt: 500,
      id: 'a4',
      role: 'assistant',
      timestamp: 10,
      parts: Array.from({ length: 40 }, (_, i) => ({
        ...textPart(`segment ${i}`),
        completedAt: 500,
        timestamp: 10
      }))
    }
  ]
  const manyLocal: ChatMessage[] = [
    {
      id: 'a4',
      role: 'assistant',
      parts: Array.from({ length: 40 }, (_, i) => ({
        ...textPart(`segment   ${i} updated`),
        completedAt: 400,
        timestamp: 20
      }))
    }
  ]
  const replaceMany = vi.spyOn(String.prototype, 'replace')
  try {
    expect(reconcileLocalAssistantTimeline(manyStored, manyLocal)[0]).toBe(manyStored[0])
    expect(replaceMany).not.toHaveBeenCalled()
  } finally {
    replaceMany.mockRestore()
  }
})

it('keeps the length this window measured on the last stored reply of the turn (#178248)', () => {
  const receipt = { complete: true, row_ids: [21, 22, 23, 24] } as ChatMessage['persistedTurn']
  const reply = (id: string, rowId: number, extra: Partial<ChatMessage> = {}): ChatMessage => ({
    id,
    parts: [textPart(id)],
    role: 'assistant',
    rowId,
    ...extra
  })
  const stored = [reply('earlier', 12), reply('before the correction', 22), reply('after the correction', 24)]
  const live = [reply('earlier', 12), reply('live', 24, { durationS: 6, persistedTurn: receipt })]
  const lengths = (messages: ChatMessage[]) => messages.map(message => message.durationS)
  const merged = preserveLocalAssistantErrors(stored, live)

  expect(lengths(merged)).toEqual([undefined, undefined, 6])
  // The next refresh meets the merged rows, which hold no receipt any more.
  expect(lengths(preserveLocalAssistantErrors(stored, merged))).toEqual([undefined, undefined, 6])
})
