import { macOptionComposedText } from '@hermes/shared'
import type { Terminal } from '@xterm/xterm'

import { translateNow } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'
import { triggerHaptic } from '@/lib/haptics'
import { keybindHandled, keybindHandledAction } from '@/lib/keybinds/handled-keys'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { notify } from '@/store/notifications'

import { terminalClipboardIntent } from './clipboard'
import { isMacPlatform } from './selection'
import { registerTerminalContextMenu } from './terminal-context-menu'

// `onData` also carries xterm-generated replies to DSR/CPR/DA queries during
// shell startup. Treat only real key events (plus explicit paste/drop/inject
// paths) as user activity, or an untouched refresh re-saves boot rows.
export function bindTerminalActivity(term: Terminal, host: HTMLElement, markActivity: () => void): () => void {
  const keyDisposable = term.onKey(markActivity)

  const onPointerActivity = (event: PointerEvent) => {
    if (event.button === 1 || term.modes.mouseTrackingMode !== 'none') {
      markActivity()
    }
  }

  const onWheelActivity = () => {
    if (term.modes.mouseTrackingMode !== 'none') {
      markActivity()
    }
  }

  // Capture: xterm's textarea stops a native paste from bubbling.
  const onPasteActivity = (event: ClipboardEvent) => {
    if (event.clipboardData?.getData('text/plain')) {
      markActivity()
    }
  }

  host.addEventListener('beforeinput', markActivity)
  host.addEventListener('compositionstart', markActivity)
  host.addEventListener('paste', onPasteActivity, true)
  host.addEventListener('pointerdown', onPointerActivity)
  host.addEventListener('wheel', onWheelActivity)

  return () => {
    keyDisposable.dispose()
    host.removeEventListener('beforeinput', markActivity)
    host.removeEventListener('paste', onPasteActivity, true)
    host.removeEventListener('compositionstart', markActivity)
    host.removeEventListener('pointerdown', onPointerActivity)
    host.removeEventListener('wheel', onWheelActivity)
  }
}

// A handled chord that switches the tab or session on screen consumes its key:
// the terminal may no longer be visible, so ⌃Tab must not also send Tab (or
// ⌃⇧Tab Backtab) to the shell, nor a Ctrl+digit tab/session jump its control
// byte (Ctrl+3 is ESC). Moving focus to another pane leaves the terminal the
// same way: bound to Ctrl+H it must not also send Backspace. Keyed to the
// action, so a rebound chord follows.
const SWITCHING_ACTION =
  /^(?:session\.(?:next|prev|slot\.\d+)|view\.tabSlot\.\d+|view\.focusPane(?:Left|Right|Up|Down))$/

function handledAsSwitch(event: KeyboardEvent): boolean {
  const actionId = keybindHandledAction(event)

  return actionId !== undefined && SWITCHING_ACTION.test(actionId)
}

// How long after the chord a browser's paste event may still arrive.
const NATIVE_PASTE_WAIT_MS = 500

// A browser that refuses the chord's paste sends no event at all, so its absence
// is the only sign: say how to paste instead of doing nothing.
function watchNativePaste(host: HTMLElement): { expect: () => void; stop: () => void } {
  let timer = 0

  const stop = () => {
    window.clearTimeout(timer)
    host.removeEventListener('paste', stop, true)
  }

  const expectPaste = () => {
    stop()
    host.addEventListener('paste', stop, true)
    timer = window.setTimeout(() => {
      stop()
      notify({ id: 'terminal-paste-refused', kind: 'info', message: translateNow('rightSidebar.terminalPasteRefused') })
    }, NATIVE_PASTE_WAIT_MS)
  }

  return { expect: expectPaste, stop }
}

// Right-click menu, the focus-routed Ctrl/Cmd+R, and copy/paste chords. Paste
// and ^R count as session activity. Returns the context-menu registration teardown.
export function bindTerminalClipboard(
  term: Terminal,
  host: HTMLElement,
  markActivity: () => void,
  writeInput: (data: string) => void,
  hasSession: () => boolean
): () => void {
  // The app context menu resolves right-clicks on this host through the
  // registered handle: xterm's selection is not a DOM selection, so the
  // DOM resolver would see nothing here. The same handle answers the
  // focus-routed Ctrl/Cmd+R: main claimed the keystroke, so re-deliver the
  // ^R byte to the PTY ourselves (#96482).
  const unregisterContextMenu = registerTerminalContextMenu(host, {
    getSelection: () => term.getSelection(),
    paste: text => {
      markActivity()
      term.focus()
      term.paste(text)
    },
    reload: () => {
      markActivity()
      writeInput('\x12')
    },
    selectAll: () => term.selectAll(),
    // Main claimed the close-tab chord; preserve readline word erase while
    // the shell is alive, and let the caller close a disconnected tab.
    wordErase: () => {
      markActivity()

      if (!hasSession()) {
        return false
      }

      writeInput('\x17')

      return true
    }
  })

  const nativePaste = watchNativePaste(host)

  // Copy/paste chords. Returning false stops xterm from also sending the key
  // to the PTY; every path that doesn't copy or paste returns true, so plain
  // Ctrl+C with no selection still interrupts the running process.
  term.attachCustomKeyEventHandler(event => {
    // The window keybind dispatcher runs in capture, before xterm. A plain Alt
    // chord it ran as a Hermes action (a browser tab's Alt+T, Alt+[) must not
    // also reach the shell as its Meta key (ESC t, ESC [), and neither may a
    // tab/session switch (see SWITCHING_ACTION). Other Ctrl chords stay
    // shared, as natively: Ctrl+D is still EOF and Ctrl+B a tmux prefix.
    if (keybindHandled(event) && ((event.altKey && !event.ctrlKey && !event.metaKey) || handledAsSwitch(event))) {
      return false
    }

    // Meta mode would send ESC + key for an Option chord that types a layout's
    // punctuation (German Option+L = `@`); type the character instead.
    const composed = macOptionComposedText(event, isMacPlatform())

    if (composed) {
      event.preventDefault()
      markActivity()
      term.input(composed, true)

      return false
    }

    const intent = terminalClipboardIntent(event, {
      hasSelection: Boolean(term.getSelection()),
      isMac: isMacPlatform()
    })

    if (!intent) {
      return true
    }

    // A browser denies or prompts for clipboard reads (Firefox), so leave the
    // chord uncancelled: its native paste reaches xterm's textarea, which
    // brackets it. Returning false keeps the chord itself off the PTY; the
    // paste listener in bindTerminalActivity records the activity.
    if (intent === 'paste' && isBrowserHostedDesktop()) {
      nativePaste.expect()

      return false
    }

    event.preventDefault()

    if (intent === 'copy') {
      const text = term.getSelection()
      // Write through the main process: the renderer's clipboard API throws
      // "Write permission denied" whenever the document isn't focused.
      void writeClipboardText(text).catch(() => {
        // Clipboard unavailable — the selection stays put so the user can retry.
      })
      term.clearSelection()
      triggerHaptic('selection')

      return false
    }
    void (async () => {
      const text = (await window.hermesDesktop?.readClipboard?.()) ?? ''

      if (text) {
        markActivity()
        term.paste(text)
      }
    })()

    return false
  })

  return () => {
    nativePaste.stop()
    unregisterContextMenu()
  }
}
