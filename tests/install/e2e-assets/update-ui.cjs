// Shared clicks only. Each route owns its receipt/process/relaunch observer.
const { inspectCaseCollisionDirty } = require('./case-collision.cjs')

async function pickAppWindow(app, log) {
  await app.firstWindow({ timeout: 120_000 })
  const deadline = Date.now() + 120_000
  for (;;) {
    for (const page of app.windows()) {
      if (await page.evaluate(() => document.querySelector('button') !== null).catch(() => false)) {
        await page.waitForLoadState('domcontentloaded')
        log(`window picked: ${page.url()}`)
        return page
      }
    }
    if (Date.now() > deadline) {
      for (const page of app.windows()) log(`window seen: ${page.url()}`)
      throw new Error('no window with app UI (a <button>) appeared within 120s')
    }
    await new Promise(resolve => setTimeout(resolve, 1_000))
  }
}

async function waitForSettingsOpen(page, aboutMenuItem, timeoutMs) {
  // Classic navigates straight to #/settings; Portal opens PortalSettingsMenu
  // whose About & Updates entry is a role="menuitem" that navigates on click.
  const urlReady = page.waitForURL(/[#/]settings(?:[/?]|$)/, { timeout: timeoutMs })
  const menuReady = typeof aboutMenuItem.waitFor === 'function'
    ? aboutMenuItem.waitFor({ state: 'visible', timeout: timeoutMs })
    : (async () => {
        const deadline = Date.now() + timeoutMs
        while (Date.now() < deadline) {
          if (await aboutMenuItem.isVisible().catch(() => false)) return
          await page.waitForTimeout(100)
        }
        throw new Error(`Timeout ${timeoutMs}ms waiting for Portal settings menu`)
      })()
  await Promise.any([urlReady, menuReady])
}

async function openAbout(page, { prepare, log, shot, confirmSettings = false, hitDump }) {
  const later = [
    page.getByRole('button', { name: /choose a provider later|skip/i }),
    page.getByText(/choose a provider later/i),
  ]
  const settings = [
    page.getByRole('button', { name: /^(?:open )?settings$/i }),
    page.getByRole('button', { name: /open settings|settings/i }),
    page.getByLabel('Open settings'), page.locator('[aria-label="Open settings"]'),
    page.locator('[title="Open settings"]'),
  ]
  const aboutMenuItem = page.getByRole('menuitem', { name: /about/i })
  const deadline = Date.now() + 180_000
  let opened = false
  for (let attempt = 1; !opened; attempt++) {
    await prepare()
    for (const locator of later) {
      try {
        await locator.first().click({ timeout: 1_500 })
        log('dismissed onboarding overlay')
        await locator.first().waitFor({ state: 'hidden', timeout: 15_000 }).catch(() => {})
        await shot(page, '01b-onboarding-dismissed')
        break
      } catch { /* the overlay may still be mounting */ }
    }
    if (await aboutMenuItem.first().isVisible().catch(() => false)) {
      opened = true
      break
    }
    for (const locator of settings) {
      try {
        await locator.first().click({ timeout: 2_500 })
        // Source shells can remount during hydration and lose a landed click.
        if (confirmSettings) await waitForSettingsOpen(page, aboutMenuItem.first(), 4_000)
        opened = true
        break
      } catch (error) { log(`[overlay] settings click failed: ${String(error).split('\n')[0]}`) }
    }
    if (!opened && hitDump && (attempt === 1 || attempt % 5 === 0)) log(`[overlay] hit-test: ${await hitDump()}`)
    if (!opened && Date.now() > deadline) {
      await shot(page, 'ERROR-no-settings-button')
      throw new Error('Settings not clickable within 180s')
    }
  }
  await page.waitForTimeout(1_500)
  await shot(page, '02-settings-open')
  const about = [
    aboutMenuItem,
    page.getByRole('tab', { name: /about/i }),
    page.getByRole('button', { name: /about/i }),
    page.getByText('About', { exact: true }),
  ]
  const aboutDeadline = Date.now() + 30_000
  for (;;) {
    for (const locator of about) {
      try {
        if (!await locator.first().isVisible()) continue
        await locator.first().click({ timeout: 2_500 })
        if (confirmSettings && locator === aboutMenuItem && typeof page.waitForURL === 'function') {
          await page.waitForURL(/[#/]settings(?:[/?]|$)/, { timeout: 10_000 })
        }
        await page.waitForTimeout(1_500)
        await shot(page, '03-about-panel')
        return
      } catch { /* old releases use different controls */ }
    }
    if (Date.now() > aboutDeadline) {
      await shot(page, 'ERROR-no-about-tab')
      throw new Error('could not find the About section in Settings')
    }
    await page.waitForTimeout(500)
  }
}

async function assertStagedBranch(page, expectedSha, log, { repoDir, gitExe } = {}) {
  let status
  for (let attempt = 0; attempt < 3; attempt++) {
    status = await page.evaluate(() => window.hermesDesktop.updates.check({ force: true }))
    log(`[source-branch-check] ${JSON.stringify(status)}`)
    // The app's mount-time poller can fetch the same origin/main concurrently;
    // Git rejects the losing ref update even though the winning fetch succeeded.
    // Retry only that transient lock race, never a missing channel or other error.
    if (status.error !== 'fetch-failed' || !/cannot lock ref 'refs\/remotes\/origin\/main'/.test(status.message || '')) break
    await page.waitForTimeout(1_000)
  }
  // Historical Desktop status has no updateAvailable field: its About/overlay
  // offers the button when behind > 0. A newer checker states updateAvailable
  // and leaves behind null when it cannot count (GitHub compare does not know a
  // staged commit). Never accept an explicit false, a dirty source tree, or
  // merely a matching remote tip.
  const offered = status.updateAvailable === undefined
    ? Number.isInteger(status.behind) && status.behind > 0
    : status.updateAvailable === true
  let dirtyRefused = status.dirty === true
  if (dirtyRefused && repoDir) {
    try {
      const check = inspectCaseCollisionDirty(repoDir, gitExe)
      if (check.collisions.length > 0 && check.other.length === 0) {
        log(`[source-branch-check] tolerating dirty=true from HEAD case-collision only: ${check.collisions.join(', ')}`)
        dirtyRefused = false
      }
    } catch (error) {
      log(`[source-branch-check] case-collision check failed: ${error.message}`)
    }
  }
  if (status.supported !== true || status.error || dirtyRefused ||
      status.branch !== 'main' || status.targetSha !== expectedSha ||
      status.currentSha === expectedSha || !offered) {
    throw new Error('Desktop source check did not offer staged Git main; refusing to click an unrelated update')
  }
}

async function waitForUpdate(page, { log, shot }) {
  const update = page.getByRole('button', { name: /(?:update now|restart to update)/i }).first()
  const details = page.getByRole('button', { name: /^see what['’]s new$/i }).first()
  const deadline = Date.now() + 180_000
  while (!await update.isVisible().catch(() => false) && Date.now() < deadline) {
    if (await details.isVisible().catch(() => false)) {
      await details.click({ timeout: 5_000 })
      log("opened See what's new")
      continue
    }
    await page.getByRole('button', { name: /^check (?:now|for updates)$/i }).first().click({ timeout: 5_000 })
      .then(() => log('nudged Check for updates')).catch(() => {})
    await page.waitForTimeout(15_000)
  }
  if (!await update.isVisible().catch(() => false)) {
    const status = await page.evaluate(() =>
      window.hermesDesktop?.updates?.check?.() ?? Promise.resolve('no updates.check bridge')
    ).catch(error => `updates.check failed: ${error.message}`)
    log(`[update-status] ${JSON.stringify(status)}`)
    await shot(page, 'ERROR-no-update-now')
    throw new Error('"Update now" never appeared after checking for updates and opening available update details')
  }
  await shot(page, '04-update-available')
  return update
}

async function readManualUpdateCommand(page) {
  const title = page.getByText(/^Update from your terminal$/i).first()
  try {
    await title.waitFor({ state: 'visible', timeout: 5_000 })
  } catch {
    return null
  }
  const text = await page.locator('code').filter({ hasText: /hermes update/i }).first().textContent()
  const command = (text || '').trim().replace(/^\$\s*/, '')
  if (!/^hermes update(?:\s|$)/.test(command)) {
    throw new Error('manual update card did not present a hermes update command')
  }
  return command
}

module.exports = { assertStagedBranch, pickAppWindow, openAbout, readManualUpdateCommand, waitForUpdate }
