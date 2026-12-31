// Asks the extension itself, from one of its pages, which static rulesets are on.

export interface PreviewUblockBootstrapWindow {
  destroy(): void
  executeJavaScript(code: string): Promise<unknown>
  loadURL(url: string): Promise<void>
}

// Turns on any ruleset the extension has configured but not yet enabled, then confirms it took.
const RECONCILE_SCRIPT = `(async () => {
  const configured = await chrome.runtime.sendMessage({ what: 'getEnabledRulesets' })
  const enabled = await chrome.declarativeNetRequest.getEnabledRulesets()
  const staticIds = Array.isArray(configured)
    ? configured.filter(id => typeof id === 'string' && id.includes('://') === false)
    : []
  const missing = staticIds.filter(id => enabled.includes(id) === false)
  if (missing.length !== 0) {
    await chrome.declarativeNetRequest.updateEnabledRulesets({ enableRulesetIds: missing })
  }
  const after = await chrome.declarativeNetRequest.getEnabledRulesets()
  return staticIds.every(id => after.includes(id))
})()`

/** False when the extension does not come up in the window's session. */
export async function reconcilePreviewUblockRulesets(
  createWindow: () => PreviewUblockBootstrapWindow,
  extensionUrl: string
): Promise<boolean> {
  const window = createWindow()

  try {
    await window.loadURL(`${extensionUrl}/dashboard.html`)

    return (await window.executeJavaScript(RECONCILE_SCRIPT)) === true
  } catch {
    return false
  } finally {
    window.destroy()
  }
}
