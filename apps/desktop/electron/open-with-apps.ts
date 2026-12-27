// The applications macOS offers for a file, as Finder's Open With submenu lists them. Launch
// Services has no Node binding, so a short JXA script asks NSWorkspace through osascript.
import { execFile } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

export interface OpenWithApplication {
  isDefault: boolean
  name: string
  path: string
}

const LIST_APPLICATIONS_JXA = `function run(argv) {
  ObjC.import('AppKit')
  const workspace = $.NSWorkspace.sharedWorkspace
  const files = $.NSFileManager.defaultManager
  const url = $.NSURL.fileURLWithPath(argv[0])
  const preferred = workspace.URLForApplicationToOpenURL(url)
  const found = workspace.URLsForApplicationsToOpenURL(url)
  const apps = []
  for (let i = 0; i < found.count; i++) {
    const appPath = ObjC.unwrap(found.objectAtIndex(i).path)
    apps.push({ name: ObjC.unwrap(files.displayNameAtPath(appPath)), path: appPath })
  }
  return JSON.stringify({ defaultApp: preferred.isNil() ? null : ObjC.unwrap(preferred.path), apps })
}`

/** Installed apps only: Launch Services also knows copies in caches and build folders (test
 *  browsers, bundled runtimes), which Finder's list keeps out of the way too. */
const installedRoots = () => [
  '/Applications/',
  '/System/Applications/',
  '/System/Volumes/Preboot/Cryptexes/App/System/Applications/',
  `${path.join(os.homedir(), 'Applications')}/`
]

/** The default app first, then the rest by name, one entry per name. */
export async function applicationsForFile(target: string): Promise<OpenWithApplication[]> {
  const { stdout } = await execFileAsync(
    '/usr/bin/osascript',
    ['-l', 'JavaScript', '-e', LIST_APPLICATIONS_JXA, target],
    {
      timeout: 5000
    }
  )

  const { apps, defaultApp } = JSON.parse(stdout) as {
    apps: { name: string; path: string }[]
    defaultApp: null | string
  }

  const roots = installedRoots()
  const seen = new Set<string>()

  return apps
    .filter(app => app.path === defaultApp || roots.some(root => app.path.startsWith(root)))
    .map(app => ({ isDefault: app.path === defaultApp, name: app.name.replace(/\.app$/, ''), path: app.path }))
    .sort((a, b) => Number(b.isDefault) - Number(a.isDefault) || a.name.localeCompare(b.name))
    .filter(app => !seen.has(app.name) && Boolean(seen.add(app.name)))
}
