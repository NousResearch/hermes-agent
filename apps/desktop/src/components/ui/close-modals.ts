const OPEN_MODAL = ':is([role="dialog"], [role="alertdialog"])[data-state="open"]'
const CHECK_MS = 30
const CLOSING_MS = 1000

/** Closes the open sheets and dialogs as Escape would, the top one first, and resolves once they are gone. One
 *  that refuses Escape stays, with those under it. */
export async function closeModals(): Promise<void> {
  for (;;) {
    const top = [...document.querySelectorAll(OPEN_MODAL)].at(-1)

    if (!top) {
      return
    }

    top.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape' }))

    // It keeps answering Escape until it has left the page.
    for (let waited = 0; top.isConnected; waited += CHECK_MS) {
      if (waited >= CLOSING_MS) {
        return
      }

      await new Promise(resolve => setTimeout(resolve, CHECK_MS))
    }
  }
}
