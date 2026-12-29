// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { pickRevealLabel } from './reveal-label'

const pick = () => pickRevealLabel('Reveal in Finder', 'Show in Explorer', 'Open containing folder')

describe('pickRevealLabel', () => {
  afterEach(() => vi.restoreAllMocks())

  it.each([
    ['macOS', 'MacIntel', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', 'Reveal in Finder'],
    ['Windows', 'Win32', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)', 'Show in Explorer'],
    ['Linux', 'Linux x86_64', 'Mozilla/5.0 (X11; Linux x86_64)', 'Open containing folder'],
    // jsdom's default userAgent contains `darwin`; `/win/i` matched it as Windows.
    ['a darwin user agent with no platform', '', 'Mozilla/5.0 (darwin) AppleWebKit/537.36 jsdom/26', 'Open containing folder']
  ])('labels %s', (_name, platform, agent, expected) => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform)
    vi.spyOn(navigator, 'userAgent', 'get').mockReturnValue(agent)

    expect(pick()).toBe(expected)
  })
})
