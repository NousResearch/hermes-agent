import { describe, expect, it } from 'vitest'

import { remarkChatFileLinks, rewriteChatFileLinkUrl } from './remark-chat-file-links'

// Regression for #166225 (and #82140 / #131842): chat file links rewrite at
// the mdast stage so CommonMark labels, titles, nested brackets, parentheses,
// and same-tree reference links route cleanly without raw-source regexes.
describe('rewriteChatFileLinkUrl', () => {
  it.each([
    ['docs/report.md', '#preview/docs%2Freport.md'],
    ['docs/project-status.md#todo', '#preview/docs%2Fproject-status.md'],
    ['docs/guide.md#section-2.1', '#preview/docs%2Fguide.md'],
    ['docs/guide.md#part/one', '#preview/docs%2Fguide.md'],
    ['./docs/summary.md', '#preview/.%2Fdocs%2Fsummary.md'],
    ['../other.md#notes', '#preview/..%2Fother.md'],
    ['README.md', '#preview/README.md'],
    ['src/app.tsx#L42', '#preview/src%2Fapp.tsx'],
    ['assets/demo.mp4', '#preview/assets%2Fdemo.mp4'],
    ['assets/shot.png', '#preview/assets%2Fshot.png'],
    ['./docs/My Notes/todo.md#sec-1', '#preview/.%2Fdocs%2FMy%20Notes%2Ftodo.md'],
    ['My Docs/guide.md#sec', '#preview/My%20Docs%2Fguide.md'],
    [' docs/guide.md ', '#preview/docs%2Fguide.md'],
    ['docs/report_(final).md', '#preview/docs%2Freport_%28final%29.md'],
    ['/home/user/project-status.md#todo', '#preview/%2Fhome%2Fuser%2Fproject-status.md'],
    ['~/notes.md#intro', '#preview/~%2Fnotes.md'],
    ['file:///srv/docs/guide.md#todo', '#preview/file%3A%2F%2F%2Fsrv%2Fdocs%2Fguide.md'],
    ['C:\\docs\\guide.md#todo', '#preview/C%3A%5Cdocs%5Cguide.md'],
    ['/home/user/report #1.md', '#preview/%2Fhome%2Fuser%2Freport%20%231.md'],
    ['docs/report #1.md#todo', '#preview/docs%2Freport%20%231.md'],
    ['/notes #2/guide.md#todo', '#preview/%2Fnotes%20%232%2Fguide.md'],
    ['/tmp/demo.mp4', '#media:%2Ftmp%2Fdemo.mp4'],
    ['/tmp/clip (1).mp4', '#media:%2Ftmp%2Fclip%20%281%29.mp4'],
    ['file:///tmp/demo.mp4', '#media:file%3A%2F%2F%2Ftmp%2Fdemo.mp4']
  ])('rewrites %s to %s', (input, expected) => {
    expect(rewriteChatFileLinkUrl(input)).toBe(expected)
  })

  it.each([
    '',
    '   ',
    '#section-2',
    'pricing',
    'release.v2',
    'docs/getting-started',
    './docs/getting-started',
    '../getting-started',
    'example.com',
    'example.com/guide.md',
    'github.com/org/repo/README.md',
    'www.example.md',
    'docs/guide.md?v=2',
    'docs/page?format=x.md#sec',
    'https://example.com/docs/guide.md',
    'mailto:a@b.com',
    '//cdn.example.com/a.js',
    '//server/share/a.md',
    String.raw`\\server\share\a.md`,
    String.raw`\server\share\a.md`,
    String.raw`/\server/share/a.md`,
    String.raw`\/server/share/a.md`,
    '/%2f/server/a.md',
    '/%5c/server/a.md',
    '/docs/..//archive/guide.md',
    '/docs/%2e%2e//evil.com/a.md',
    'file://server/share/a.md',
    'file://localhost/tmp/a.md',
    'file:////server/share/a.md',
    'file:///%2f/server/a.md',
    'file:///%5c/server/a.md',
    '\u00a0docs/a.md',
    '\u00ad//evil.com/a.md',
    '\u180e//evil.com/a.md',
    '\u200b//evil.com/a.md',
    '\u200bdocs/a.md',
    '\u200bfile://evil/share/a.md',
    '\u202e//evil.com/a.md',
    '\u2066docs/a.md',
    '\ufeff//evil.com/a.md',
    '\ufeffdocs/a.md',
    'javascript:alert(1)',
    'data:text/html,<script>alert(1)</script>',
    'docs/\tguide.md',
    'docs/\nguide.md',
    `${'a'.repeat(4097)}.md`
  ])('leaves %s unrewritten', input => {
    expect(rewriteChatFileLinkUrl(input)).toBeNull()
  })
})

describe('remarkChatFileLinks', () => {
  it('rewrites inline links and same-tree linkReference nodes without mutating shared definitions', () => {
    const tree = {
      children: [
        {
          children: [{ type: 'inlineCode', value: 'src/app.tsx' }],
          title: 'App entry',
          type: 'link',
          url: 'src/app.tsx#L10'
        },
        {
          children: [{ type: 'text', value: 'Guide' }],
          identifier: 'doc',
          type: 'linkReference'
        },
        {
          identifier: 'doc',
          type: 'imageReference'
        },
        {
          children: [{ type: 'text', value: 'Plans' }],
          type: 'link',
          url: 'pricing'
        },
        {
          identifier: 'doc',
          title: 'Project guide',
          type: 'definition',
          url: 'docs/guide.md#intro'
        },
        {
          identifier: 'doc',
          title: 'Duplicate definition loses per CommonMark 4.7',
          type: 'definition',
          url: 'docs/other.md'
        }
      ],
      type: 'root'
    }

    remarkChatFileLinks()(tree)

    expect(tree.children[0]).toEqual({
      children: [{ type: 'inlineCode', value: 'src/app.tsx' }],
      title: 'App entry',
      type: 'link',
      url: '#preview/src%2Fapp.tsx'
    })
    expect(tree.children[1]).toEqual({
      children: [{ type: 'text', value: 'Guide' }],
      title: 'Project guide',
      type: 'link',
      url: '#preview/docs%2Fguide.md'
    })
    expect(tree.children[2]).toEqual({ identifier: 'doc', type: 'imageReference' })
    expect(tree.children[3]).toEqual({
      children: [{ type: 'text', value: 'Plans' }],
      type: 'link',
      url: 'pricing'
    })
    expect(tree.children[4]).toEqual({
      identifier: 'doc',
      title: 'Project guide',
      type: 'definition',
      url: 'docs/guide.md#intro'
    })
  })

  it('honors an empty first definition per CommonMark 4.7 instead of falling through to a later definition', () => {
    const tree = {
      children: [
        {
          children: [{ type: 'text', value: 'Empty' }],
          identifier: 'doc',
          type: 'linkReference'
        },
        {
          identifier: 'doc',
          type: 'definition',
          url: ''
        },
        {
          identifier: 'doc',
          type: 'definition',
          url: 'docs/secret.md'
        }
      ],
      type: 'root'
    }

    remarkChatFileLinks()(tree)

    expect(tree.children[0]).toEqual({
      children: [{ type: 'text', value: 'Empty' }],
      identifier: 'doc',
      type: 'linkReference'
    })
  })

  it('keeps relative links unrewritten when relative: false is passed for sessionless surfaces', () => {
    expect(rewriteChatFileLinkUrl('docs/guide.md', { relative: false })).toBeNull()
    expect(rewriteChatFileLinkUrl('src/app.tsx#L10', { relative: false })).toBeNull()
    expect(rewriteChatFileLinkUrl('/home/user/report.md', { relative: false })).toBe(
      '#preview/%2Fhome%2Fuser%2Freport.md'
    )
    expect(rewriteChatFileLinkUrl('~/notes.md', { relative: false })).toBe('#preview/~%2Fnotes.md')
  })
})
