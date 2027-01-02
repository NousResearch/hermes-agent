// @vitest-environment jsdom
import { pathToFileUrl } from '@hermes/shared'
import DOMPurify from 'dompurify'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { readDesktopFileDataUrl } = vi.hoisted(() => ({ readDesktopFileDataUrl: vi.fn() }))

vi.mock('@/lib/desktop-fs', () => ({
  isDesktopFsRemoteMode: () => true,
  readDesktopFileDataUrl,
  readDesktopFileText: vi.fn()
}))

import {
  decodeRemoteHtml,
  isLoopbackPreviewUrl,
  localPreviewTarget,
  normalizeOrLocalPreviewTarget,
  openPreviewTargetInBrowser,
  sanitizeRemoteHtml,
  validatedRemoteHtmlDataUrl
} from './local-preview'
import { previewArtifactKey } from './preview-targets'

describe('isLoopbackPreviewUrl', () => {
  it.each(['http://localhost:5173', 'https://127.0.0.2:8443/app', 'http://0.0.0.0:3000', 'http://[::1]:4173'])(
    'accepts loopback origin %s',
    url => {
      expect(isLoopbackPreviewUrl(url)).toBe(true)
    }
  )

  // mDNS and LAN names are other devices (homeassistant.local), not the dev
  // server the agent is building.
  it.each(['https://x.com', 'https://localhost.example.com', 'http://homeassistant.local:8123', 'not a URL'])(
    'rejects non-loopback or malformed origin %s',
    url => {
      expect(isLoopbackPreviewUrl(url)).toBe(false)
    }
  )
})

const remoteTarget = {
  kind: 'file' as const,
  label: 'report.html',
  path: '/srv/report.html',
  previewKind: 'html' as const,
  source: '/srv/report.html',
  url: 'file:///srv/report.html'
}

// Static reports retain the original sanitizer independently of the script sandbox.
function staticPreview(dataUrl: string) {
  const html = decodeRemoteHtml(dataUrl)

  return html === null ? null : sanitizeRemoteHtml(html)
}

describe('remote HTML previews', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.hermesDesktop = {
      normalizePreviewTarget: vi.fn(async () => remoteTarget)
    } as never
  })

  it('loads bounded authenticated bytes while retaining the canonical file URL', async () => {
    const dataUrl = `data:text/html;base64,${btoa('<h1>remote</h1>')}`
    readDesktopFileDataUrl.mockResolvedValue(dataUrl)

    await expect(normalizeOrLocalPreviewTarget('/srv/report.html')).resolves.toEqual({
      ...remoteTarget,
      dataUrl
    })
    // No session scope: the read names none.
    expect(readDesktopFileDataUrl).toHaveBeenCalledWith('/srv/report.html', undefined)
  })

  it('falls back to source mode when the transport is not canonical HTML', async () => {
    readDesktopFileDataUrl.mockResolvedValue('data:text/plain;base64,SGVsbG8=')

    await expect(normalizeOrLocalPreviewTarget('/srv/report.html')).resolves.toMatchObject({
      renderMode: 'source',
      transient: true,
      url: 'file:///srv/report.html'
    })
  })

  it('rejects malformed or non-canonical base64', () => {
    expect(validatedRemoteHtmlDataUrl('data:text/html;base64,')).toBe('data:text/html;base64,')
    expect(validatedRemoteHtmlDataUrl('data:text/html;base64,SGVsbG8=')).toBe('data:text/html;base64,SGVsbG8=')
    expect(validatedRemoteHtmlDataUrl('data:text/html;base64,SGVsbG9=')).toBeNull()
    expect(validatedRemoteHtmlDataUrl('data:text/html;base64,SGVsbG8')).toBeNull()
    expect(validatedRemoteHtmlDataUrl('data:text/html;base64,SGVsbG8%3D')).toBeNull()
  })

  it('validates multi-megabyte remote HTML base64 without regex stack overflow (HADESK-884)', () => {
    // 9 MiB raw payload -> 12 MiB base64 (would overflow V8 regex stack under `(?:...)*`).
    const largePayload = 'QUFB'.repeat(3 * 1024 * 1024)
    const dataUrl = `data:text/html;base64,${largePayload}`

    expect(validatedRemoteHtmlDataUrl(dataUrl)).toBe(dataUrl)
  })

  it('wraps remote HTML in a deny-by-default content policy', () => {
    const html =
      '<meta http-equiv="refresh" content="0;url=https://example.test"><a href="https://example.test">remote</a>'

    const document = staticPreview(`data:text/html;base64,${btoa(html)}`)

    expect(document).toContain(`default-src 'none'`)
    expect(document).toContain(`form-action 'none'`)
    expect(document).toContain('<a>remote</a>')
    expect(document).not.toContain('refresh')
    expect(document).not.toContain('https://example.test')
  })

  it('strips scripts in the static sanitizer', () => {
    const html =
      '<p>safe</p><script>document.body.textContent = "SCRIPT-RAN"</script><template><script>TEMPLATE-SCRIPT</script></template>'

    const document = staticPreview(`data:text/html;base64,${btoa(html)}`)

    expect(document).toContain('<p>safe</p>')
    expect(document).not.toContain('<script')
    expect(document).not.toContain('SCRIPT-RAN')
    expect(document).not.toContain('TEMPLATE-SCRIPT')
  })

  it('does not create scripts when sanitized HTML is reparsed', () => {
    const html = '<form><math><mtext></form><form><mglyph><style></math><script>MUTATION-SCRIPT</script>'

    const sanitized = staticPreview(`data:text/html;base64,${btoa(html)}`)

    expect(sanitized).not.toContain('<script')
    expect(new DOMParser().parseFromString(sanitized ?? '', 'text/html').querySelector('script')).toBeNull()
  })

  it('decodes remote HTML as UTF-8', () => {
    const html = '<p>café 😀</p>'
    const payload = btoa(String.fromCharCode(...new TextEncoder().encode(html)))

    expect(staticPreview(`data:text/html;base64,${payload}`)).toContain(html)
  })

  it('preserves inline style blocks with tag-like comments, strings, SVG data URIs, CDO tokens, and compact range queries', () => {
    const html = [
      '<!doctype html>',
      '<html><head><style>',
      '/* Usage: add <body>, <link rel="stylesheet" href="/theme.css">, and <div class="sky"></div> */',
      '<!-- body { background: #241b2f; } -->',
      'div/*<body>*/.card { color: rgb(255, 126, 219); }',
      '.badge::before { content: "<b>ok</b> \\<tag> <0> <a < b <"; }',
      `.svg-q { background-image: url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'></svg>"); }`,
      '.svg-u { background-image: url(data:image/svg+xml,<svg></svg>); }',
      '.svg-u-hex { background-image: url(data:image/svg+xml,<svg>\\3c /svg>); }',
      '.tw-\\[\\<600px\\] { width: 100%; } .tw-\\[\\"q\\"\\] { height: 2px; } /* <div> */ .after-q { display: flex; }',
      '@import "theme.css" (width<600px);',
      '@media(width<600px) { .minified { display: block; } }',
      '@media (width<600px) { .narrow { display: block; } }',
      '@media (width</* <div> */600px) { .narrow-comment { display: grid; } }',
      '@media (width/* <div> */<600px) { .comment-before { display: inline; } }',
      '@media (width<calc(600px /* <div> */)) { .math-comment { display: block; } }',
      '@media (width<abs(-600px)) { .math-abs { display: block; } }',
      '@media (aspect-ratio<16/9) { .ratio { display: block; } }',
      '@media (aspect-ratio<16/+9) { .ratio-plus { display: block; } }',
      '@container (300px<width<900px) { .mid { opacity: 1; } }',
      '</style></head>',
      '<body><div class="card"><a href="https://example.test">link</a></div><script>window.ran = 1</script></body></html>'
    ].join('\n')
    const payload = btoa(String.fromCharCode(...new TextEncoder().encode(html)))

    const sanitized = staticPreview(`data:text/html;base64,${payload}`)
    const parsed = new DOMParser().parseFromString(sanitized ?? '', 'text/html')
    const css = parsed.querySelector('style')?.textContent ?? ''

    expect(css).toContain('background: #241b2f;')
    expect(css).toContain('div/**/.card { color: rgb(255, 126, 219); }')
    expect(css).toContain('content: "\\3c b>ok\\3c /b> \\3c tag> \\3c 0> \\3c a \\3c  b \\3c ";')
    expect(css).toContain(`url("data:image/svg+xml,\\3c svg xmlns='http://www.w3.org/2000/svg'>\\3c /svg>")`)
    expect(css).toContain('url(data:image/svg+xml,\\3c svg>\\3c /svg>)')
    expect(css).toContain('.svg-u-hex { background-image: url(data:image/svg+xml,\\3c svg>\\3c /svg>); }')
    expect(css).toContain(
      '.tw-\\[\\3c 600px\\] { width: 100%; } .tw-\\[\\"q\\"\\] { height: 2px; } /**/ .after-q { display: flex; }'
    )
    expect(css).toContain('@import "theme.css" (width< 600px);')
    expect(css).toContain('@media(width< 600px)')
    expect(css).toContain('@media (width< 600px)')
    expect(css).toContain('@media (width< /**/600px)')
    expect(css).toContain('@media (width/**/< 600px)')
    expect(css).toContain('@media (width< calc(600px /**/))')
    expect(css).toContain('@media (width< abs(-600px))')
    expect(css).toContain('@media (aspect-ratio< 16/9)')
    expect(css).toContain('@media (aspect-ratio< 16/+9)')
    expect(css).toContain('@container (300px< width< 900px)')
    expect(css).not.toMatch(/<[/\w!]/)
    expect(parsed.querySelector('script')).toBeNull()
    expect(parsed.querySelector('a')?.getAttribute('href')).toBeNull()
  })

  it('preserves unrelated local rules alongside minified @media and @import range queries without loosening CSP', () => {
    const html = [
      '<!doctype html>',
      '<html><head><style>',
      '@import "theme.css" (width<600px);',
      '@media(width<600px){.compact{display:none}}',
      '.local{color:rgb(114, 241, 184);}',
      '</style></head><body><p class="local">ok</p></body></html>'
    ].join('\n')

    const sanitized = staticPreview(`data:text/html;base64,${btoa(html)}`)
    const parsed = new DOMParser().parseFromString(sanitized ?? '', 'text/html')
    const css = parsed.querySelector('style')?.textContent ?? ''
    const csp = parsed.querySelector('meta[http-equiv="Content-Security-Policy"]')?.getAttribute('content') ?? ''

    expect(css).toContain('@import "theme.css" (width< 600px);')
    expect(css).toContain('@media(width< 600px){.compact{display:none}}')
    expect(css).toContain('.local{color:rgb(114, 241, 184);}')
    expect(csp).toContain("default-src 'none'")
    expect(csp).toContain("style-src 'unsafe-inline'")
  })

  it('keeps comments without tag-like sequences intact and leaves global DOMPurify hooks untouched', () => {
    const html =
      '<!doctype html><html><head><style>/* safe comment */ body { color: #111; }</style></head><body></body></html>'
    const sanitized = staticPreview(`data:text/html;base64,${btoa(html)}`)

    expect(sanitized).toContain('/* safe comment */ body { color: #111; }')
    expect(
      DOMPurify.sanitize(
        '<!doctype html><html><head><style>/* <body> */ body{color:red}</style></head><body></body></html>',
        {
          WHOLE_DOCUMENT: true
        }
      )
    ).not.toContain('<style')
  })

  it('ignores clobbered form.parentNode when walking style ancestors', () => {
    const protoParentNode = Object.getOwnPropertyDescriptor(Node.prototype, 'parentNode')?.get
    expect(protoParentNode).toBeTypeOf('function')

    let clobberedReads = 0
    Object.defineProperty(HTMLFormElement.prototype, 'parentNode', {
      configurable: true,
      get(this: HTMLFormElement) {
        const named = this.elements.namedItem('parentNode')

        if (named) {
          clobberedReads += 1

          if (clobberedReads > 20) {
            throw new Error('clobbered form.parentNode loop')
          }

          return named
        }

        return protoParentNode?.call(this) ?? null
      }
    })

    try {
      const benignInForm =
        '<!doctype html><html><body><form><style>body { color: red; }</style><input name="parentNode"></form></body></html>'
      const benignSanitized = staticPreview(`data:text/html;base64,${btoa(benignInForm)}`)

      expect(benignSanitized).toContain('<style>body { color: red; }</style>')

      const mathFormBypass =
        '<!doctype html><html><body><math><mtext><form><style>/* <div> */ body { color: red; }</style><input name="parentNode"><input name="parentNode"></form></mtext></math></body></html>'
      const mathSanitized = staticPreview(`data:text/html;base64,${btoa(mathFormBypass)}`)

      expect(mathSanitized).not.toContain('<style')
    } finally {
      Reflect.deleteProperty(HTMLFormElement.prototype, 'parentNode')
    }
  })

  it.each([
    [
      'raw HTML tag in style',
      '<!doctype html><html><head><style><img src=x onerror=alert(1)></style></head><body></body></html>'
    ],
    [
      'raw script tag in style',
      '<!doctype html><html><head><style><script>alert(1)</script></style></head><body></body></html>'
    ],
    ['SVG foreign-namespace style', '<svg><style>/* <div> */<img src=x onerror=alert(1)></style></svg>'],
    [
      'SVG foreignObject nested style',
      '<svg><foreignObject><style>/* <div> */<img src=x onerror=alert(1)></style></foreignObject></svg>'
    ],
    [
      'style close breakout',
      '<!doctype html><html><head><style>body{color:red}/*</style><script>alert(1)</script>*/</style></head><body></body></html>'
    ]
  ])('still strips unsafe markup in %s', (_label, html) => {
    const sanitized = staticPreview(`data:text/html;base64,${btoa(html)}`)
    const parsed = new DOMParser().parseFromString(sanitized ?? '', 'text/html')

    expect(sanitized).not.toContain('<script')
    expect(sanitized).not.toContain('onerror')
    expect(sanitized).not.toContain('alert(1)')
    expect(parsed.querySelector('script')).toBeNull()
  })

  it.each([
    ['MathML mtext nested style', '<math><mtext><style>/* <div> */ body { color: red; }</style></mtext></math>'],
    [
      'unterminated CSS string followed by raw tag on next line',
      '<!doctype html><html><head><style>a { content: "unterminated\n<img src=x onerror=alert(1)> }</style></head><body></body></html>'
    ],
    [
      'unterminated unquoted url() followed by raw tag on next line',
      '<!doctype html><html><head><style>a { background: url(https://example.test/a\n<img src=x onerror=alert(1)>) }</style></head><body></body></html>'
    ],
    [
      'same-line whitespace inside invalid unquoted url()',
      '<!doctype html><html><head><style>a { background: url(https://example.test/a <img src=x onerror=alert(1)>) }</style></head><body></body></html>'
    ],
    [
      'same-line whitespace plus quoted tag inside invalid unquoted url()',
      '<!doctype html><html><head><style>a { background: url(https://example.test/a "<img src=x onerror=alert(1)>") }</style></head><body></body></html>'
    ],
    [
      'raw tag inside non-range CSS function',
      '<!doctype html><html><head><style>a { width: calc(<img src=x onerror=alert(1)>); }</style></head><body></body></html>'
    ],
    [
      'raw tag after operand inside non-range CSS function',
      '<!doctype html><html><head><style>a { width: calc(10px <img src=x onerror=alert(1)>); }</style></head><body></body></html>'
    ],
    [
      'raw tag inside bare media parens without range operand',
      '<!doctype html><html><head><style>@media (<img src=x onerror=alert(1)>) { a { color: red; } }</style></head><body></body></html>'
    ],
    [
      'raw tag after left operand inside media parens',
      '<!doctype html><html><head><style>@media (10px <img src=x onerror=alert(1)>) { a { color: red; } }</style></head><body></body></html>'
    ],
    [
      'void raw tag after left operand inside media parens',
      '<!doctype html><html><head><style>@media (10px <br>) { a { color: red; } }</style></head><body></body></html>'
    ],
    [
      'raw tag inside CSS math function in media range',
      '<!doctype html><html><head><style>@media (width<abs(<img src=x onerror=alert(1)>)) { a { color: red; } }</style></head><body></body></html>'
    ],
    [
      'extra whitespace after hex escape inside invalid unquoted url()',
      '<!doctype html><html><head><style>a { background: url(data:image/svg+xml,\\3c  <img src=x onerror=alert(1)>) }</style></head><body></body></html>'
    ]
  ])('leaves %s un-neutralized so DOMPurify drops the style block', (_label, html) => {
    const sanitized = staticPreview(`data:text/html;base64,${btoa(html)}`)

    expect(sanitized).not.toContain('<style')
    expect(sanitized).not.toContain('onerror')
  })

  it('stages remote HTML before opening it in the system browser', async () => {
    const dataUrl = `data:text/html;base64,${btoa('<h1>remote</h1>')}`
    const saveImageBuffer = vi.fn(async (_data: ArrayBuffer | Uint8Array, _ext: string) => '/tmp/report #1?.html')
    const openPreviewInBrowser = vi.fn(async () => undefined)
    window.hermesDesktop = { openPreviewInBrowser, saveImageBuffer } as never

    await openPreviewTargetInBrowser({ ...remoteTarget, dataUrl })

    expect(new TextDecoder().decode(saveImageBuffer.mock.calls[0]?.[0])).toBe('<h1>remote</h1>')
    expect(saveImageBuffer).toHaveBeenCalledWith(expect.any(Uint8Array), '.html')
    expect(openPreviewInBrowser).toHaveBeenCalledWith('file:///tmp/report%20%231%3F.html')
  })

  // saveImageBuffer rejects an empty buffer; an empty remote document still opens, as a blank page.
  it('stages an empty remote HTML document as a blank page', async () => {
    const saveImageBuffer = vi.fn(async (_data: ArrayBuffer | Uint8Array, _ext: string) => '/tmp/empty.html')
    const openPreviewInBrowser = vi.fn(async () => undefined)
    window.hermesDesktop = { openPreviewInBrowser, saveImageBuffer } as never

    await openPreviewTargetInBrowser({ ...remoteTarget, dataUrl: 'data:text/html;base64,' })

    expect(new TextDecoder().decode(saveImageBuffer.mock.calls[0]?.[0])).toBe('<!doctype html>')
    expect(openPreviewInBrowser).toHaveBeenCalledWith('file:///tmp/empty.html')
  })

  it('passes browser blob staging URLs through unchanged', async () => {
    const dataUrl = `data:text/html;base64,${btoa('<h1>remote</h1>')}`
    const saveImageBuffer = vi.fn(async () => 'blob:http://127.0.0.1:9119/preview')
    const openPreviewInBrowser = vi.fn(async () => undefined)
    window.hermesDesktop = { openPreviewInBrowser, saveImageBuffer } as never

    await openPreviewTargetInBrowser({ ...remoteTarget, dataUrl })

    expect(openPreviewInBrowser).toHaveBeenCalledWith('blob:http://127.0.0.1:9119/preview')
  })

  it('serializes UNC staging paths as file URLs', async () => {
    const dataUrl = `data:text/html;base64,${btoa('<h1>remote</h1>')}`
    const saveImageBuffer = vi.fn(async () => '\\\\server\\share\\report #1.html')
    const openPreviewInBrowser = vi.fn(async () => undefined)
    window.hermesDesktop = { openPreviewInBrowser, saveImageBuffer } as never

    await openPreviewTargetInBrowser({ ...remoteTarget, dataUrl })

    expect(openPreviewInBrowser).toHaveBeenCalledWith('file://server/share/report%20%231.html')
  })

  it('preserves backslashes in POSIX local file paths', () => {
    expect(localPreviewTarget('/tmp/report\\draft.html')?.url).toBe('file:///tmp/report%5Cdraft.html')
  })

  // #85132: a Windows absolute path is absolute; joining it onto cwd made
  // `/repo/C:\\Users\\...` which no filesystem has.
  it.each(['C:\\Users\\me\\report.html', 'C:/Users/me/report.html', '\\\\server\\share\\report.html'])(
    'treats Windows absolute path %s as absolute instead of joining it onto cwd',
    raw => {
      expect(localPreviewTarget(raw, '/repo')).toMatchObject({ label: 'report.html', path: raw, previewKind: 'html' })
    }
  )

  it('still joins relative paths onto cwd', () => {
    expect(localPreviewTarget('out/report.html', '/repo')?.path).toBe('/repo/out/report.html')
  })

  it('preserves POSIX double-slash file paths', () => {
    expect(localPreviewTarget('//srv/share/report #1?.html')?.url).toBe('file:////srv/share/report%20%231%3F.html')
  })

  it('decodes a compact Windows drive file URL without joining it onto cwd', () => {
    expect(localPreviewTarget('file:C:/work%20tree/image.png', '/repo')).toMatchObject({
      path: 'C:\\work tree\\image.png',
      previewKind: 'image'
    })
  })

  it('opens ordinary targets without staging them', async () => {
    const openPreviewInBrowser = vi.fn(async () => undefined)
    const saveImageBuffer = vi.fn()
    window.hermesDesktop = { openPreviewInBrowser, saveImageBuffer } as never

    await openPreviewTargetInBrowser(remoteTarget)

    expect(saveImageBuffer).not.toHaveBeenCalled()
    expect(openPreviewInBrowser).toHaveBeenCalledWith(remoteTarget.url)
  })

  it('keeps local HTML source browser opens on their existing path', async () => {
    const openPreviewInBrowser = vi.fn(async () => undefined)
    window.hermesDesktop = { openPreviewInBrowser } as never

    await openPreviewTargetInBrowser({
      ...remoteTarget,
      renderMode: 'source',
      source: '/tmp/local.html',
      url: 'file:///tmp/local.html'
    })

    expect(openPreviewInBrowser).toHaveBeenCalledWith('file:///tmp/local.html')
  })

  it('does not send failed remote HTML paths to the local browser', async () => {
    const openPreviewInBrowser = vi.fn(async () => undefined)
    window.hermesDesktop = { openPreviewInBrowser } as never

    await expect(
      openPreviewTargetInBrowser({ ...remoteTarget, renderMode: 'source', transient: true })
    ).rejects.toThrow('Remote HTML preview could not be loaded')
    expect(openPreviewInBrowser).not.toHaveBeenCalled()
  })
})

describe('preview path resolution', () => {
  // Drive and UNC URLs read back as native Windows paths, so a UNC target
  // keeps its host when re-serialized instead of becoming `file:////server/...`.
  it.each([
    'C:\\work tree\\résumé #1.py',
    '\\\\server\\share\\source.py',
    '/srv/source.py',
    '/srv/name\\with%20spaces.py',
    '//srv/share/source.py'
  ])('resolves the file URL of %s back to the same filesystem target', path => {
    const target = localPreviewTarget(pathToFileUrl(path), '/unrelated/cwd')

    expect(target?.path).toBe(path)
    expect(target?.url).toBe(pathToFileUrl(path))
  })

  it.each([
    ['file:///C:/work%20tree/source.py', 'C:\\work tree\\source.py', 'file:///C%3A/work%20tree/source.py'],
    ['file://server/share/source.py', '\\\\server\\share\\source.py', 'file://server/share/source.py']
  ])('reads %s as the Windows path %s', (url, path, fileUrl) => {
    expect(localPreviewTarget(url)).toMatchObject({ label: 'source.py', path, url: fileUrl })
  })

  // Decoding `..%2f` would add a segment the URL parser never normalized. Such
  // a URL keeps its text undecoded, as an unparseable one does, and the preview
  // artifact key leaves it raw too.
  it.each(['file:///srv/project/..%2f..%2fetc/passwd', 'file:///C:/work/..%5c..%5cWindows/win.ini'])(
    'does not decode the encoded separators in %s into path segments',
    url => {
      expect(localPreviewTarget(url, '/unrelated/cwd')?.path).toBe(url.slice('file://'.length))
      expect(previewArtifactKey(url, '/unrelated/cwd')).toBe(url)
    }
  )

  it('keeps absolute filesystem targets independent of the working directory', async () => {
    window.hermesDesktop = { normalizePreviewTarget: vi.fn(async () => null) } as never
    const cwd = 'C:\\work tree'

    const absolutePaths = [
      'C:\\work tree\\source.py',
      'D:/other project/source.py',
      '\\\\server\\share\\source.py',
      '/srv/source.py',
      '//srv/share/source.py'
    ]

    for (const path of absolutePaths) {
      await expect(normalizeOrLocalPreviewTarget(path, cwd)).resolves.toMatchObject({ path })
    }

    // Relative targets join through the separator-normalizing resolver.
    await expect(normalizeOrLocalPreviewTarget('source.py', cwd)).resolves.toMatchObject({
      path: 'C:/work tree/source.py'
    })
  })
})

describe('PDF previews', () => {
  it('classifies PDF files as PDF previews', () => {
    expect(localPreviewTarget('/tmp/spec.pdf')).toMatchObject({
      path: '/tmp/spec.pdf',
      previewKind: 'pdf'
    })
  })

  it('keeps ordinary text files on the source-preview path', () => {
    expect(localPreviewTarget('/tmp/spec.md')).toMatchObject({
      language: 'markdown',
      previewKind: 'text'
    })
  })

  it('does not UTF-8-enrich remote PDFs before loading their bytes', async () => {
    vi.clearAllMocks()
    window.hermesDesktop = {
      normalizePreviewTarget: vi.fn(async () => null)
    } as never

    await expect(normalizeOrLocalPreviewTarget('/remote/spec.pdf')).resolves.toMatchObject({
      path: '/remote/spec.pdf',
      previewKind: 'pdf'
    })
    expect(readDesktopFileDataUrl).not.toHaveBeenCalled()
  })
})
