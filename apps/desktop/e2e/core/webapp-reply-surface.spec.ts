import { execFile } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'
import { promisify } from 'node:util'

import { expect, test } from '@playwright/test'

import { composer, coreAppEnv, recordWebSockets, REPO_ROOT, send, webappLaunchLink, withWebapp } from './harness'

test('Webapp takes over file delivery in a CLI chat without replacing its cached prompt', async () => {
  await withWebapp('reply', async (sandbox, provider, browser) => {
    const launch = webappLaunchLink(sandbox)
    const title = 'Terminal handoff'
    const python = process.env.HERMES_E2E_PYTHON || 'python3'
    const env = coreAppEnv(sandbox)
    const archive = path.join(sandbox.hermesHome, 'delivery.zip')
    const runPython = promisify(execFile)

    await runPython(python, ['-c', 'import sys, zipfile; zipfile.ZipFile(sys.argv[1], "w").close()', archive], { env })
    provider.script('U1-terminal', [{ text: ['Ready for delivery'] }])
    // Keep Node's event loop free: the CLI is waiting for this test's provider.
    await runPython(
      python,
      ['-m', 'hermes_cli.main', 'chat', '--cli', '--source', 'cli', '--continue', title, '--create-if-missing', '-q', 'U1-terminal prepare'],
      { cwd: REPO_ROOT, env }
    )
    const initial = provider.completions.find(entry => entry.marker === 'U1-terminal')!.body
    expect(initial.messages[0].content).toContain('no attachment channel')

    const page = await browser.newPage()
    const ws = recordWebSockets(page)
    await page.goto(launch)
    await expect(composer(page)).toBeVisible()
    await page.getByRole('button', { name: title, exact: true }).click()
    await expect(page.getByText('Ready for delivery').first()).toBeVisible()
    provider.script('U2-browser', [{ text: [`## Files ready\n\nMEDIA:${archive}`] }])
    await send(page, 'U2-browser send the archive', 'Enter', ws)
    await provider.streamStarted('U2-browser')
    expect(ws.sent.find(frame => frame.method === 'prompt.submit')?.params.surface).toBe('desktop')
    const followup = provider.completions.find(entry => entry.marker === 'U2-browser')!.body
    expect(followup.messages[0]).toEqual(initial.messages[0])
    expect(followup.tools).toEqual(initial.tools)
    expect(followup.messages.at(-1).content).toContain('Markdown renders')
    expect(followup.messages.at(-1).content).toContain('MEDIA:/absolute/path/to/file')
    await expect(page.getByRole('heading', { name: 'Files ready' })).toBeVisible()
    await expect(page.getByText('delivery.zip', { exact: true }).first()).toBeVisible()
    await page.reload()
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: 'Download', exact: true }).click()
    ])
    expect(fs.readFileSync(await download.path())).toEqual(fs.readFileSync(archive))
  })
})
