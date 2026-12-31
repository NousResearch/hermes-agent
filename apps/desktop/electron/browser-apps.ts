/**
 * browser-apps.ts
 *
 * Which browser applications are installed, for the "open in <browser>" link
 * menu rows a desktop plugin renders. Electron-free: the filesystem probe is
 * injected (exists / homedir / env), so detection is unit-tested without
 * loading electron — the same shape as external-open.ts.
 *
 * macOS answers by application-bundle name (the `open -a <name>` target);
 * Windows and Linux answer by executable path/name (the spawn target). Only
 * browsers on this curated list are reported: a general "every app that
 * handles https" scan needs LaunchServices / desktop-entry parsing and buys
 * little over a name the user can type by hand in the plugin's settings.
 */

export interface BrowserApp {
  /** Stable slug (`google-chrome`), used as a list key. */
  id: string
  /** Display name (`Google Chrome`). */
  name: string
  /** Launch target: macOS app name or bundle path; elsewhere an executable
   *  name or absolute path. */
  app: string
}

export interface BrowserDetectionDeps {
  platform: NodeJS.Platform
  exists: (path: string) => boolean
  homedir: string
  env: Record<string, string | undefined>
}

const MAC_CANDIDATES: ReadonlyArray<{ id: string; name: string }> = [
  { id: 'safari', name: 'Safari' },
  { id: 'google-chrome', name: 'Google Chrome' },
  { id: 'google-chrome-canary', name: 'Google Chrome Canary' },
  { id: 'chromium', name: 'Chromium' },
  { id: 'firefox', name: 'Firefox' },
  { id: 'firefox-developer-edition', name: 'Firefox Developer Edition' },
  { id: 'arc', name: 'Arc' },
  { id: 'microsoft-edge', name: 'Microsoft Edge' },
  { id: 'brave-browser', name: 'Brave Browser' },
  { id: 'vivaldi', name: 'Vivaldi' },
  { id: 'opera', name: 'Opera' },
  { id: 'orion', name: 'Orion' },
  { id: 'zen-browser', name: 'Zen Browser' },
  { id: 'librewolf', name: 'LibreWolf' },
  { id: 'waterfox', name: 'Waterfox' },
  { id: 'floorp', name: 'Floorp' }
]

interface BinaryCandidate {
  id: string
  name: string
  /** Executable names probed on PATH-style directories. */
  binaries: readonly string[]
}

const LINUX_CANDIDATES: ReadonlyArray<BinaryCandidate> = [
  { id: 'google-chrome', name: 'Google Chrome', binaries: ['google-chrome-stable', 'google-chrome'] },
  { id: 'chromium', name: 'Chromium', binaries: ['chromium', 'chromium-browser'] },
  { id: 'firefox', name: 'Firefox', binaries: ['firefox'] },
  { id: 'brave-browser', name: 'Brave Browser', binaries: ['brave-browser'] },
  { id: 'microsoft-edge', name: 'Microsoft Edge', binaries: ['microsoft-edge-stable', 'microsoft-edge'] },
  { id: 'vivaldi', name: 'Vivaldi', binaries: ['vivaldi-stable', 'vivaldi'] },
  { id: 'opera', name: 'Opera', binaries: ['opera'] }
]

const LINUX_BIN_DIRS = ['/usr/local/bin', '/usr/bin', '/snap/bin', '/var/lib/flatpak/exports/bin']

interface WindowsCandidate {
  id: string
  name: string
  /** Path segments relative to one of the roots below. */
  paths: readonly string[]
}

const WINDOWS_CANDIDATES: ReadonlyArray<WindowsCandidate> = [
  {
    id: 'google-chrome',
    name: 'Google Chrome',
    paths: ['Google/Chrome/Application/chrome.exe']
  },
  {
    id: 'microsoft-edge',
    name: 'Microsoft Edge',
    paths: ['Microsoft/Edge/Application/msedge.exe']
  },
  { id: 'firefox', name: 'Firefox', paths: ['Mozilla Firefox/firefox.exe'] },
  {
    id: 'brave-browser',
    name: 'Brave Browser',
    paths: ['BraveSoftware/Brave-Browser/Application/brave.exe']
  }
]

export function detectBrowserApps(deps: BrowserDetectionDeps): BrowserApp[] {
  const found: BrowserApp[] = []
  const seen = new Set<string>()
  const add = (entry: BrowserApp) => {
    if (!seen.has(entry.app)) {
      seen.add(entry.app)
      found.push(entry)
    }
  }

  if (deps.platform === 'darwin') {
    const roots = ['/Applications', `${deps.homedir}/Applications`, '/System/Applications']

    for (const candidate of MAC_CANDIDATES) {
      const bundle = `${candidate.name}.app`

      if (roots.some(root => deps.exists(`${root}/${bundle}`))) {
        add({ app: candidate.name, id: candidate.id, name: candidate.name })
      }
    }

    return found
  }

  if (deps.platform === 'win32') {
    const roots = [
      deps.env.ProgramFiles,
      deps.env['ProgramFiles(x86)'],
      deps.env.LOCALAPPDATA ? `${deps.env.LOCALAPPDATA}\\Programs` : undefined
    ].filter((root): root is string => Boolean(root))

    for (const candidate of WINDOWS_CANDIDATES) {
      for (const root of roots) {
        const hit = candidate.paths
          .map(path => `${root}\\${path.replace(/\//g, '\\')}`)
          .find(path => deps.exists(path))

        if (hit) {
          add({ app: hit, id: candidate.id, name: candidate.name })
          break
        }
      }
    }

    return found
  }

  const pathDirs = `${deps.env.PATH ?? ''}`.split(':').filter(Boolean)
  const dirs = [...LINUX_BIN_DIRS, ...pathDirs]

  for (const candidate of LINUX_CANDIDATES) {
    for (const binary of candidate.binaries) {
      const hit = dirs.find(dir => deps.exists(`${dir}/${binary}`))

      if (hit) {
        add({ app: `${hit}/${binary}`, id: candidate.id, name: candidate.name })
        break
      }
    }
  }

  return found
}
