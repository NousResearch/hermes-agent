import { cleanup, render, screen } from '@testing-library/react'
import { defaultRehypePlugins } from 'streamdown'
import { afterEach, describe, expect, it } from 'vitest'

import {
  DESKTOP_REHYPE_PLUGINS,
  DesktopStreamdown,
  rehypeBlockAmbiguousRelativeLinks,
  rehypeBlockPostHardenAmbiguousRelativeLinks
} from './streamdown-rehype'

describe('DESKTOP_REHYPE_PLUGINS', () => {
  afterEach(cleanup)

  it('registers distinct pre- and post-harden guards around harden with linkBlockPolicy text-only', () => {
    const defaultHarden = defaultRehypePlugins.harden
    const defaultHardenFn = Array.isArray(defaultHarden) ? defaultHarden[0] : defaultHarden

    const preGuardIndex = DESKTOP_REHYPE_PLUGINS.indexOf(rehypeBlockAmbiguousRelativeLinks as never)
    const postGuardIndex = DESKTOP_REHYPE_PLUGINS.indexOf(rehypeBlockPostHardenAmbiguousRelativeLinks as never)
    const hardenIndex = DESKTOP_REHYPE_PLUGINS.findIndex(entry => Array.isArray(entry) && entry[0] === defaultHardenFn)

    expect(preGuardIndex).toBeGreaterThanOrEqual(0)
    expect(hardenIndex).toBe(preGuardIndex + 1)
    expect(postGuardIndex).toBe(hardenIndex + 1)
    expect(rehypeBlockPostHardenAmbiguousRelativeLinks).not.toBe(rehypeBlockAmbiguousRelativeLinks)

    const hardenEntry = DESKTOP_REHYPE_PLUGINS[hardenIndex]
    expect(Array.isArray(hardenEntry)).toBe(true)
    expect((hardenEntry as [unknown, Record<string, unknown>])[1]?.linkBlockPolicy).toBe('text-only')
  })

  it('demotes ambiguous, control-obfuscated, and NBSP-prefixed protocol-relative/UNC/dot-relative hrefs', () => {
    const blockedHrefs = [
      '//evil.com/x',
      String.raw`/\evil/share`,
      String.raw`\/evil/share`,
      String.raw`\\evil\share`,
      '/%2f/evil.com',
      '/%2F/evil.com',
      '/%5c/evil.com',
      '/%5C/evil.com',
      './route',
      '../route',
      '/.//evil.com/x',
      '/%2e//evil.com/x',
      '/x/..//evil.com/a',
      '/docs/..//archive/guide.md',
      '/docs/%2e%2e//evil.com/x',
      '/..//evil.com/y',
      '/\t/evil.com/x',
      '/\n/evil.com/x',
      '/\r/evil.com/x',
      '/\t\\evil.com/x',
      '/%2\tf/evil.com',
      '/%5\tc/evil.com',
      '.\t/route',
      '.\t./route',
      '\u00a0//evil.com/x',
      '\u00a0/\t/evil.com/x',
      '\u00ad//evil.com/x',
      '\u180e//evil.com/x',
      '\u200b//evil.com/x',
      '\u200b/\t/evil.com/x',
      '\u202e//evil.com/x',
      '\u2066//evil.com/x',
      '\ufeff//evil.com/x',
      '\u0000//evil.com/x',
      '\u000b//evil.com/x',
      '\f//evil.com/x'
    ]
    const allowedHrefs = ['https://example.com', '#section-2', '#preview/docs%2Fguide.md', '/home/user/report.md']

    const makeAnchor = (href: string) => ({
      children: [{ type: 'text', value: href }],
      properties: { href },
      tagName: 'a',
      type: 'element'
    })

    const tree = {
      children: [...blockedHrefs.map(makeAnchor), ...allowedHrefs.map(makeAnchor)],
      type: 'root'
    }

    rehypeBlockAmbiguousRelativeLinks()(tree)

    for (let i = 0; i < blockedHrefs.length; i += 1) {
      expect(tree.children[i].tagName, blockedHrefs[i]).toBe('span')
      expect(tree.children[i].properties, blockedHrefs[i]).toEqual({})
    }

    for (let i = 0; i < allowedHrefs.length; i += 1) {
      const node = tree.children[blockedHrefs.length + i]
      expect(node.tagName, allowedHrefs[i]).toBe('a')
      expect(node.properties?.href, allowedHrefs[i]).toBe(allowedHrefs[i])
    }
  })

  it('renders DesktopStreamdown without [blocked] while keeping URL hardening intact (including post-harden dot-segment normalization)', () => {
    const { container } = render(
      <DesktopStreamdown linkSafety={{ enabled: false }} mode="static" parseIncompleteMarkdown={false}>
        {
          'See [plans](pricing), <a href="/&#9;/evil.com/x">tab</a>, <a href="&#160;//evil.com/x">nbsp</a>, <a href="&#8203;//evil.com/x">zwsp</a>, <a href="&#8238;//evil.com/x">bidi</a>, <a href="&#8294;//evil.com/x">lri</a>, <a href="&#65279;//evil.com/x">bom</a>, <a href="/.//evil.com/x">dot</a>, <a href="/%2e//evil.com/x">encdot</a>, <a href="/x/..//evil.com/a">updot</a>, <a href="/docs/..//archive/guide.md">nesteddot</a>, <a href="/..//evil.com/y">rootup</a>, [bad](javascript:alert(1)), [file](file://evil/share/a.md), and [ok](https://example.com).'
        }
      </DesktopStreamdown>
    )

    expect(container.textContent).not.toContain('[blocked]')
    for (const label of [
      'plans',
      'tab',
      'nbsp',
      'zwsp',
      'bidi',
      'lri',
      'bom',
      'dot',
      'encdot',
      'updot',
      'nesteddot',
      'rootup',
      'bad',
      'file',
      'ok'
    ]) {
      expect(container.textContent).toContain(label)
    }

    const links = screen.getAllByRole('link')
    expect(links).toHaveLength(1)
    expect(links[0]?.getAttribute('href')).toBe('https://example.com/')
  })

  it('keeps DESKTOP_REHYPE_PLUGINS when callers pass explicit rehypePlugins={undefined}', () => {
    const { container } = render(
      <DesktopStreamdown
        linkSafety={{ enabled: false }}
        mode="static"
        parseIncompleteMarkdown={false}
        rehypePlugins={undefined}
      >
        {'See [plans](pricing) and <a href="/.//evil.com/x">dot</a>.'}
      </DesktopStreamdown>
    )

    expect(container.textContent).toContain('plans')
    expect(container.textContent).toContain('dot')
    expect(container.textContent).not.toContain('[blocked]')
    expect(container.querySelector('a')).toBeNull()
  })
})
