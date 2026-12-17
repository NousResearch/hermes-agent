import { describe, expect, it } from 'vitest'

import { detectArtifact } from './artifact-detect'
import {
  explainerOutline,
  explainerRequestFormat,
  isSupportedExplainerRenderer,
  parseExplainer,
  snippetInsertText,
  traceLastIndex,
  traceStates
} from './code-explainer'

export const LOGIN_TRACE = {
  title: 'POST /login trace',
  renderer: 'trace',
  placement: 'inline',
  samples: [{ label: 'request body', value: '{"user":"ada","password":"•••"}' }],
  sources: [
    { path: 'src/auth/login.ts', line: 42, label: 'login handler' },
    { path: 'src/auth/session.ts' }
  ],
  steps: [
    { from: 'Browser', to: 'API', label: 'POST /login', detail: 'JSON body', source: 0 },
    {
      from: 'API',
      to: 'DB',
      label: 'look up user',
      failure: { label: '401 Unauthorized', detail: 'password mismatch' }
    },
    { from: 'API', to: 'Browser', label: 'Set-Cookie session', source: 1 }
  ]
}

const LABELS = { failure: 'On failure', sample: 'Sample input', sources: 'Sources' }

describe('parseExplainer', () => {
  it('reads a trace spec and drops out-of-range source refs', () => {
    const spec = parseExplainer(JSON.stringify({ ...LOGIN_TRACE, steps: [{ label: 'x', source: 9 }] }))

    expect(spec?.steps[0]?.source).toBeUndefined()
    expect(spec?.renderer).toBe('trace')
    expect(spec?.placement).toBe('inline')
  })

  it('is null for a mid-stream prefix or a spec without steps', () => {
    expect(parseExplainer(JSON.stringify(LOGIN_TRACE).slice(0, 60))).toBeNull()
    expect(parseExplainer(JSON.stringify({ title: 'empty', steps: [] }))).toBeNull()
  })
})

describe('trace walk', () => {
  const spec = parseExplainer(JSON.stringify(LOGIN_TRACE))!

  it('walks every step on the happy path', () => {
    expect(traceLastIndex(spec, false)).toBe(2)
    expect(traceStates(spec, 1, false)).toEqual(['done', 'current', 'pending'])
  })

  it('stops at the failing step and skips the rest when the failure path is on', () => {
    expect(traceLastIndex(spec, true)).toBe(1)
    expect(traceStates(spec, 5, true)).toEqual(['done', 'failed', 'skipped'])
  })
})

describe('unsupported renderer', () => {
  it('falls back to a readable outline naming samples, failure and sources', () => {
    const spec = parseExplainer(JSON.stringify({ ...LOGIN_TRACE, renderer: 'atlas-genui' }))!

    expect(isSupportedExplainerRenderer(spec)).toBe(false)
    expect(explainerOutline(spec, LABELS)).toBe(
      [
        'POST /login trace',
        '',
        'Sample input (request body): {"user":"ada","password":"•••"}',
        '',
        '1. Browser → API: POST /login — JSON body [src/auth/login.ts:42]',
        '2. API → DB: look up user',
        '   ✗ On failure: 401 Unauthorized — password mismatch',
        '3. API → Browser: Set-Cookie session [src/auth/session.ts]',
        '',
        'Sources:',
        '- login handler (src/auth/login.ts:42)',
        '- src/auth/session.ts'
      ].join('\n')
    )
  })
})

describe('placement', () => {
  it('promotes only panel explainers to a rail artifact', () => {
    expect(detectArtifact('explainer', JSON.stringify(LOGIN_TRACE))).toBeNull()
    expect(detectArtifact('explainer', JSON.stringify({ ...LOGIN_TRACE, placement: 'panel' }))).toEqual({
      kind: 'explainer',
      language: 'explainer',
      title: 'POST /login trace'
    })
  })

  it('the composer shortcut carries the request plus the chosen placement', () => {
    expect(snippetInsertText('explainTracePanel', 'Trace it.')).toBe(`Trace it.\n\n${explainerRequestFormat('panel')}`)
    expect(explainerRequestFormat('panel')).toContain('"placement": "panel"')
    expect(snippetInsertText('explainTraceInline', 'x')).toContain('```explainer')
    expect(snippetInsertText('codeReview', 'Review.')).toBe('Review.')
  })
})
