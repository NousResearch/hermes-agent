// #77311: the renderer heap ceiling knob (`desktop.renderer_max_old_space_mb`)
// and `desktop.electron_flags` must reach app.commandLine on packaged launches
// that never go through the `hermes desktop` launcher.
import { describe, expect, it, vi } from 'vitest'

import { applyLaunchSwitches, planLaunchSwitches, readDesktopLaunchConfig } from './renderer-heap-flags'

function launchCommandLine(initial: Record<string, string> = {}) {
  const switches = new Map(Object.entries(initial))

  return {
    getSwitchValue: (name: string) => switches.get(name) ?? '',
    appendSwitch: (name: string, value = '') => switches.set(name, value)
  }
}

describe('soft navigation crash prevention', () => {
  it('turns off Blink soft navigation measurement on macOS Chromium 152 before the renderer starts', () => {
    const commandLine = launchCommandLine()
    applyLaunchSwitches(commandLine, readDesktopLaunchConfig(''), [], 'darwin', '152.0.7977.169')

    expect(commandLine.getSwitchValue('disable-features')).toBe('SoftNavigationDetection')
  })

  it('preserves the effective feature list, including launcher precedence over packaged config', () => {
    const config = readDesktopLaunchConfig('desktop:\n  electron_flags:\n    - --disable-features=One,Two\n')
    const packaged = launchCommandLine()
    applyLaunchSwitches(packaged, config, [], 'darwin', '152.0')
    expect(packaged.getSwitchValue('disable-features')).toBe('One,Two,SoftNavigationDetection')

    const launched = launchCommandLine({ 'disable-features': 'Three,Four' })
    applyLaunchSwitches(launched, config, ['--disable-features=Three,Four'], 'darwin', '152.0')
    expect(launched.getSwitchValue('disable-features')).toBe('Three,Four,SoftNavigationDetection')
  })

  it('respects explicit choices without duplicating a feature or matching a longer name', () => {
    const config = readDesktopLaunchConfig('')
    const disabled = launchCommandLine({ 'disable-features': 'Other,SoftNavigationDetection' })
    applyLaunchSwitches(disabled, config, [], 'darwin', '152.0')
    expect(disabled.getSwitchValue('disable-features')).toBe('Other,SoftNavigationDetection')

    const related = launchCommandLine({ 'enable-features': 'SoftNavigationDetectionIncludeReplaceState' })
    applyLaunchSwitches(related, config, [], 'darwin', '152.0')
    expect(related.getSwitchValue('disable-features')).toBe('SoftNavigationDetection')
  })

  it.each([
    'SoftNavigationDetection',
    'SoftNavigationDetection<Study',
    'SoftNavigationDetection.Group:mode/on',
    'SoftNavigationDetection :mode/on',
    '*SoftNavigationDetection'
  ])('preserves an explicit --enable-features entry for %s', entry => {
    const commandLine = launchCommandLine({ 'enable-features': `Other,${entry}`, 'disable-features': 'Unrelated' })
    applyLaunchSwitches(commandLine, readDesktopLaunchConfig(''), [], 'darwin', '152.0')
    expect(commandLine.getSwitchValue('disable-features')).toBe('Unrelated')
  })

  it.each([
    ['linux', '152.0'],
    ['win32', '152.0'],
    ['darwin', '160.0']
  ] as const)('leaves the effective feature list alone on %s Chromium %s', (platform, chrome) => {
    const commandLine = launchCommandLine({ 'disable-features': 'Other' })
    applyLaunchSwitches(commandLine, readDesktopLaunchConfig(''), [], platform, chrome)
    expect(commandLine.getSwitchValue('disable-features')).toBe('Other')
  })
})

describe('renderer heap flags', () => {
  it('reads both launch keys from config.yaml and plans a well-formed js-flags switch', () => {
    const cfg = readDesktopLaunchConfig(
      [
        'model:',
        '  default: x',
        'desktop:',
        '  font_family: ""',
        '  electron_flags:',
        '    - --ozone-platform=x11',
        '    - "--js-flags=--expose-gc"',
        '  renderer_max_old_space_mb: 2048  # ceiling',
        'terminal:',
        '  electron_flags: [--not-desktop]'
      ].join('\n')
    )

    expect(cfg).toEqual({
      electronFlags: ['--ozone-platform=x11', '--js-flags=--expose-gc'],
      rendererMaxOldSpaceMb: 2048
    })
    expect(planLaunchSwitches(cfg)).toEqual([
      { name: 'ozone-platform', value: 'x11' },
      { name: 'js-flags', value: '--expose-gc --max-old-space-size=2048' }
    ])
    // Default 0 = Chromium's own heap limit, nothing applied.
    expect(planLaunchSwitches(readDesktopLaunchConfig('desktop:\n  renderer_max_old_space_mb: 0\n'))).toEqual([])
  })

  it('merges with a js-flags switch already on argv instead of overwriting it', () => {
    const cfg = readDesktopLaunchConfig(
      'desktop:\n  electron_flags: [--disable-gpu]\n  renderer_max_old_space_mb: 1536\n'
    )

    const planned = planLaunchSwitches(cfg, ['/app/hermes', '--js-flags=--expose-gc', '--disable-gpu'])

    // --disable-gpu is already on the launcher's argv: not re-applied.
    expect(planned).toEqual([{ name: 'js-flags', value: '--expose-gc --max-old-space-size=1536' }])

    // Space-separated is the same switch: the argv value must reach the merge
    // (and win the ceiling) rather than being scanned as a switch of its own.
    expect(planLaunchSwitches(cfg, ['/app/hermes', '--js-flags', '--max-old-space-size=4096'])).toEqual([
      { name: 'disable-gpu' },
      { name: 'js-flags', value: '--max-old-space-size=4096' }
    ])
  })

  it('gives every window the default collection flag, and lets a user value replace it', () => {
    const jsFlags = (yaml: string, argv: string[] = []) => {
      const commandLine = launchCommandLine()
      applyLaunchSwitches(commandLine, readDesktopLaunchConfig(yaml), argv)

      return commandLine.getSwitchValue('js-flags').split(' ').filter(Boolean)
    }

    expect(jsFlags('')).toHaveLength(1)
    expect(jsFlags('desktop:\n  renderer_max_old_space_mb: 2048\n')).toEqual([
      '--max-old-space-size=2048',
      ...jsFlags('')
    ])
    expect(jsFlags('desktop:\n  electron_flags: ["--js-flags=--heap_growing_percent=0"]\n')).toEqual([
      '--heap_growing_percent=0'
    ])
    expect(jsFlags('', ['--js-flags=--heap-growing-percent=0'])).toEqual(['--heap-growing-percent=0'])
    // V8 takes one leading dash as well as two: a single-dash user value is the same flag.
    expect(jsFlags('', ['--js-flags=-heap-growing-percent=0'])).toEqual(['-heap-growing-percent=0'])
    expect(jsFlags('desktop:\n  electron_flags: ["--js-flags=-heap_growing_percent=0"]\n')).toEqual([
      '-heap_growing_percent=0'
    ])
  })

  it('keeps a commented or blank-line-separated opt-out instead of applying the default over it', () => {
    const optOut = '    - "--js-flags=--heap-growing-percent=0"'

    const flags = (...lines: string[]) => readDesktopLaunchConfig(lines.join('\n')).electronFlags

    expect(flags('desktop:', '  electron_flags:', "    # back to V8's own behaviour", optOut)).toEqual([
      '--js-flags=--heap-growing-percent=0'
    ])
    expect(flags('desktop:', '  electron_flags:', '', optOut)).toEqual(['--js-flags=--heap-growing-percent=0'])
    expect(flags('desktop:', '  electron_flags:', `${optOut}  # off`)).toEqual(['--js-flags=--heap-growing-percent=0'])
    expect(flags('desktop:', '  electron_flags:', '    - --disable-gpu', '    # memory', optOut)).toEqual([
      '--disable-gpu',
      '--js-flags=--heap-growing-percent=0'
    ])
    expect(flags('desktop:', '# memory', '  electron_flags:', optOut)).toEqual(['--js-flags=--heap-growing-percent=0'])
    expect(flags('desktop:', '  electron_flags: # memory', optOut)).toEqual(['--js-flags=--heap-growing-percent=0'])
    // The list ends at the next key, even when a comment sits between them.
    expect(
      flags('desktop:', '  electron_flags:', optOut, '  # other list', '  extra_args:', '    - --not-a-flag')
    ).toEqual(['--js-flags=--heap-growing-percent=0'])
    // A `#` inside quotes or inside a word is part of the value, not a comment.
    expect(flags('desktop:', '  electron_flags:', '    - "--user-agent=a #b"  # ua', '    - --foo=a#b')).toEqual([
      '--user-agent=a #b',
      '--foo=a#b'
    ])

    const commandLine = launchCommandLine()
    applyLaunchSwitches(
      commandLine,
      readDesktopLaunchConfig(
        ['desktop:', '  electron_flags:', `${optOut}  # off`, '', '  renderer_max_old_space_mb: 2048'].join('\n')
      ),
      []
    )
    expect(commandLine.getSwitchValue('js-flags')).toBe('--heap-growing-percent=0 --max-old-space-size=2048')
  })

  it('reads the renderer_accessibility opt-out for packaged launches (#118271)', () => {
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: false\n').rendererAccessibility).toBe(false)
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: "off"  # perf\n').rendererAccessibility).toBe(
      false
    )
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: true\n').rendererAccessibility).toBe(true)
    // Bare `0` is the string '0' to this reader (no YAML parser), but the
    // unquoted form a user actually writes must opt out like the quoted one.
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: 0\n').rendererAccessibility).toBe(false)
    // `disabled`/`enabled` mirror the launcher's word list so both launch
    // paths accept the same vocabulary (#118271 review).
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: disabled\n').rendererAccessibility).toBe(false)
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: "Disabled"\n').rendererAccessibility).toBe(
      false
    )
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: enabled\n').rendererAccessibility).toBe(true)
    // Absent or unreadable: unset, so the app keeps its own default.
    expect(readDesktopLaunchConfig('desktop:\n  font_family: ""\n').rendererAccessibility).toBeUndefined()
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: maybe\n').rendererAccessibility).toBeUndefined()
  })

  it('warns once when a desktop block names the keys in an indentation it cannot read', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    // Valid YAML, unsupported subset (four-space keys / two-space list items).
    expect(readDesktopLaunchConfig('desktop:\n    renderer_max_old_space_mb: 2048\n')).toEqual({
      electronFlags: [],
      rendererMaxOldSpaceMb: 0
    })
    expect(warn).toHaveBeenCalledTimes(1)

    // A desktop block that never mentions them is not a misconfiguration.
    readDesktopLaunchConfig('desktop:\n  font_family: ""\n')
    expect(warn).toHaveBeenCalledTimes(1)

    // Nor is a commented-out key.
    readDesktopLaunchConfig(
      'desktop:\n#  electron_flags: [--disable-gpu]\n  # renderer_max_old_space_mb: 2048\n  font_family: ""\n'
    )
    expect(warn).toHaveBeenCalledTimes(1)

    warn.mockRestore()
  })

  it('#103288: reads desktop.ssh_path as plain, single-quoted, and YAML double-quoted scalars', () => {
    const read = (value: string) =>
      readDesktopLaunchConfig(['desktop:', `  ssh_path: ${value}`, 'terminal:', '  ssh_path: nope'].join('\n')).sshPath

    expect(read('C:\\Program Files\\Git\\usr\\bin\\ssh.exe')).toBe('C:\\Program Files\\Git\\usr\\bin\\ssh.exe')
    expect(read("'C:\\Git\\usr\\bin\\ssh.exe'  # Git's client")).toBe('C:\\Git\\usr\\bin\\ssh.exe')
    expect(read('"C:\\\\Git\\\\usr\\\\bin\\\\ssh.exe"')).toBe('C:\\Git\\usr\\bin\\ssh.exe')
    expect(read('""')).toBeUndefined()
    expect(readDesktopLaunchConfig('terminal:\n  ssh_path: C:\\x.exe').sshPath).toBeUndefined()
    // An apostrophe inside a plain value is literal, so the trailing comment still goes.
    expect(read("C:\\Users\\O'Brien\\ssh.exe  # note")).toBe("C:\\Users\\O'Brien\\ssh.exe")
    expect(read('"C:\\\\Git\\\\ssh.exe" # escaped backslashes')).toBe('C:\\Git\\ssh.exe')
  })

  it('strips trailing comments around apostrophes and escaped quotes in electron_flags', () => {
    const flags = (...lines: string[]) => readDesktopLaunchConfig(['desktop:', ...lines].join('\n')).electronFlags

    expect(flags("  electron_flags: [--user-agent=O'Brien, --js-flags=--heap-growing-percent=0] # memory")).toEqual([
      "--user-agent=O'Brien",
      '--js-flags=--heap-growing-percent=0'
    ])
    expect(flags("  electron_flags: --user-agent=O'Brien # replaces --disable-gpu")).toEqual(["--user-agent=O'Brien"])
    expect(flags('  electron_flags: ["--a #1", \'--b\'] # c')).toEqual(['--a #1', '--b'])
    // An escaped quote does not close a quoted item, so its `#` stays part of the flag.
    expect(flags('  electron_flags:', '    - "--user-agent=Team \\"Alpha #1\\""  # ua')).toEqual([
      '--user-agent=Team \\"Alpha #1\\"'
    ])
    expect(flags('  electron_flags:', "    - '--user-agent=it''s #1'  # ua")).toEqual(["--user-agent=it''s #1"])
  })
})
