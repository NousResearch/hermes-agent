import { describe, expect, it } from 'vitest'

import { detectArtifact } from './artifact-detect'
import {
  explainerOutline,
  explainerRequestFormat,
  isSupportedExplainerRenderer,
  maskExplainerSource,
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
  it('keeps original citation positions without making invalid paths actionable', () => {
    const sources = [null, {}, { path: 'second.ts' }, { path: 'third.ts' }, { path: 'https://example.org' },
      { path: 'x'.repeat(401) }, { path: 'src/[REDACTED]' }, { path: 'src/login.ts?api_key=k3y-value' }]
    const steps = [0.5, 1, 2, 3, 4, 5, 6, 7].map(source => ({ label: 'step', source }))
    const spec = parseExplainer(JSON.stringify({ sources, steps }))!

    expect(explainerOutline(spec, LABELS)).toContain('3. step [second.ts]')
    expect(spec.sources.map(s => s.path)).toEqual(['second.ts', 'third.ts'])
    expect(spec.steps.map(s => s.source)).toEqual([undefined, undefined, 0, 1, undefined, undefined, undefined, undefined])
  })

  it('masks sensitive labels and non-string credentials in rendered and exported content', () => {
    const code = JSON.stringify({ ...LOGIN_TRACE, samples: [{ label: 'password', value: 'example-pass' }],
      token: ['private-item'], password: 12345678 })

    expect(parseExplainer(code)?.samples[0]?.value).toBe('[REDACTED]')
    expect(maskExplainerSource(code)).not.toMatch(/example-pass|private-item|12345678/)
  })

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
        'Sample input (request body): {"user":"ada","password":"[REDACTED]"}',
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

// Credentials a model can paste into a trace, in every field a view shows.
const SECRETS = ['example-pass', 's3cr3t-cookie', 'abcdef123456789', 'k3y-value', 'tok-9876543']

const SECRET_TRACE = {
  ...LOGIN_TRACE,
  samples: [{ label: 'request body', value: '{"user": "ada", "password": "example-pass"}' }],
  sources: [{ path: 'src/auth/login.ts?api_key=k3y-value', label: 'handler token=tok-9876543' }],
  steps: [
    { from: 'Browser', to: 'API', label: 'POST /login', source: 0 },
    {
      from: 'API',
      to: 'DB',
      label: 'look up user',
      failure: { label: '401 Unauthorized', detail: 'sent Authorization: Bearer abcdef123456789' }
    },
    { from: 'API', to: 'Browser', label: 'Set-Cookie: session=s3cr3t-cookie' }
  ]
}

describe('masking', () => {
  it('masks nested JSON request strings in both the trace and exported source', () => {
    const value = '{"user":"ada","password":12345678,"token":["private-item"]}'
    const code = JSON.stringify({ ...LOGIN_TRACE, samples: [{ label: 'body', value }] })

    for (const shown of [parseExplainer(code)!.samples[0]!.value, maskExplainerSource(code)]) {
      expect(shown).not.toMatch(/12345678|private-item/)
      expect(shown).toContain('ada')
    }
  })

  it('never falls back to raw label/value pairs when a panel has excessive nesting', () => {
    const spec = { ...LOGIN_TRACE, placement: 'panel', samples: [{ label: 'password', value: 'example-pass' }] }
    const code = JSON.stringify(spec).slice(0, -1) + ',"extra":' + '['.repeat(5000) + '0' + ']'.repeat(5000) + '}'

    expect(parseExplainer(code)?.samples[0]?.value).toBe('[REDACTED]')
    expect(maskExplainerSource(code)).not.toContain('example-pass')
    expect(maskExplainerSource('{"label":"password","value":"example-pass')).not.toContain('example-pass')
  })

  it('masks credentials the same way in the parsed spec, the outline and the rail source', () => {
    const spec = parseExplainer(JSON.stringify(SECRET_TRACE))!
    const outline = explainerOutline({ ...spec, renderer: 'atlas-genui' }, LABELS)
    const source = maskExplainerSource(JSON.stringify({ ...SECRET_TRACE, placement: 'panel' }, null, 1))

    for (const shown of [JSON.stringify(spec), outline, source]) {
      for (const secret of SECRETS) {
        expect(shown).not.toContain(secret)
      }
    }

    // The rail renders what its source view shows: one masked reading.
    expect(parseExplainer(source)!.samples).toEqual(spec.samples)
    expect(parseExplainer(source)!.steps).toEqual(spec.steps)
    expect(spec.samples[0]!.value).toContain('"user": "ada"')
    expect(outline).toContain('look up user')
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
