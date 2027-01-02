/**
 * `navigator.setAppBadge` in an in-app Browser page. Electron answers it for the whole app, without a
 * permission or a switch, so any site could put its unread count on Hermes's own Dock or taskbar icon.
 * The page sees a browser without the feature, as in Firefox. Bundled into the guest preloads, so no
 * Electron or Node imports.
 */

interface MainWorldBridge {
  executeInMainWorld(script: { func: () => unknown }): unknown
}

export function removeAppBadge(bridge: MainWorldBridge): void {
  // Runs in the page's world, where a service worker has WorkerNavigator instead.
  bridge.executeInMainWorld({
    func: () => {
      for (const name of ['setAppBadge', 'clearAppBadge']) {
        Reflect.deleteProperty(Object.getPrototypeOf(navigator), name)
      }
    }
  })
}
