import '../chat/composer/held-key'

import { useEffect, useRef } from 'react'
import { flushSync } from 'react-dom'
import { useLocation, useNavigate } from 'react-router'

import { closeActiveTab } from '@/app/chat/close-tab'
import { heldFromOldChats } from '@/app/contrib/hooks/hold-old-chats'
import { hudTargetSessionId } from '@/app/hud/handoff'
import { toggleDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { setTerminalTakeover } from '@/app/right-sidebar/store'
import { $terminalOnScreen, toggleTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { closeActiveTerminal, createTerminal, cycleTerminal } from '@/app/right-sidebar/terminal/terminals'
import { appViewForPath, isOverlayView } from '@/app/routes'
import { settingsEntryRoute } from '@/app/settings/last-page'
import { focusSettingsPageSearch } from '@/app/settings/page-search-focus'
import { goBack, historyForward } from '@/app/shell/history-position'
import { togglePaneReveal } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { restoreExpandedPane } from '@/components/pane-shell/tree/expanded-pane'
import {
  focusNeighborPane,
  isForwardedArrow,
  movePaneItem,
  openItemMenu,
  openLayer
} from '@/components/pane-shell/tree/focus-neighbor'
import { trackKeyboardPane } from '@/components/pane-shell/tree/keyboard-pane'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  restoreTreePane,
  toggleTargetZoneTabStrip
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { activateTreeTabSlot, cycleTreeTabInFocusedZone } from '@/components/pane-shell/tree/tab-zone-target'
import { onReleaseTypingFocus } from '@/components/ui/keyboard-first'
import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'
import { findBarClaimsCombo } from '@/lib/find-in-page'
import {
  contributedKeybindHandler,
  keybindAction,
  keybindActionAvailable,
  PROFILE_SLOT_COUNT,
  SESSION_SLOT_COUNT,
  TAB_SLOT_COUNT
} from '@/lib/keybinds/actions'
import { handleApprovalKey, releaseApprovalKey } from '@/lib/keybinds/approval-keys'
import {
  actionAllowedInInput,
  codeEditorClaimsCombo,
  comboFromEvent,
  IS_MAC,
  isChoiceInput,
  isEditableTarget,
  isFocusWithin,
  typedCombo
} from '@/lib/keybinds/combo'
import {
  composerFocusKeysAllowed,
  composerFocusSoftTypeChar,
  isComposerFocusSoftCombo,
  typeToFocusChar
} from '@/lib/keybinds/composer-focus-keys'
import { markKeybindHandled } from '@/lib/keybinds/handled-keys'
import { registerBuiltinActionRunner } from '@/lib/keybinds/plugin-actions'
import { openForTyping } from '@/lib/open-for-typing'
import { $archiveUndoPending } from '@/store/archive-undo'
import { openWorktreeDialog } from '@/store/coding-status'
import {
  $commandPaletteOpen,
  closeCommandPalette,
  openCommandPalettePage,
  toggleCommandPalette
} from '@/store/command-palette'
import { recordAction, recordDislike } from '@/store/desktop-metrics'
import {
  $findInPage,
  findNext as findNextMatch,
  findPrevious as findPreviousMatch,
  openFindBar
} from '@/store/find-in-page'
import { toggleHud } from '@/store/hud'
import { $showsAdvancedChrome, toggleSimpleMode } from '@/store/interface-mode'
import { $capture, $comboIndex, captureStep, endCapture, setBinding } from '@/store/keybinds'
import {
  CHAT_SIDEBAR_PANE_ID,
  cycleSidebarGrouping,
  layoutHasRightSide,
  requestSessionSearchFocus,
  setFileBrowserOpen,
  togglePanesFlipped,
  toggleRightSide,
  toggleSidebarOpen
} from '@/store/layout'
import { requestNewAgent } from '@/store/new-agent-request'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { togglePortalStatusBarOpen } from '@/store/portal-status-bar'
import { toggleBrowserTab } from '@/store/preview'
import {
  cycleProfile,
  requestProfileCreate,
  switchProfileToSlot,
  switchToDefaultProfile,
  toggleShowAllProfiles
} from '@/store/profile'
import { toggleProfileRailVisible } from '@/store/profile-rail-prefs'
import { openFolderAsProject } from '@/store/projects'
import { toggleFocusedReview } from '@/store/review'
import {
  $selectedStoredSessionId,
  setModelPickerOpen
} from '@/store/session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from '@/store/session-focus'
import { reopenLastClosedTile } from '@/store/session-states'
import {
  $switcherOpen,
  closeSwitcher,
  commitOnCtrlUp,
  noteSwitcherKeyDown,
  onSwitcherTabDown,
  onSwitcherTabUp,
  openOrAdvanceSwitcher,
  slotSessionId,
  switcherActive,
  switcherJustClosed
} from '@/store/session-switcher'
import { $portalShell } from '@/store/shell-variant'
import { toggleStatusbarVisible } from '@/store/statusbar-prefs'
import { requestThreadPageScroll } from '@/store/thread-scroll'
import { openNewWindow } from '@/store/windows'
import { useTheme } from '@/themes/context'

import {
  isMessageBoxInput,
  requestComposerDictation,
  requestComposerFocus,
  requestModelMenuToggle,
  requestVoiceToggle
} from '../chat/composer/focus'
import { handleComposerFocusChord } from '../chat/composer/focus-chord'
import { handleWindowPaste } from '../chat/composer/paste-to-focus'
import { editVisiblePreview } from '../chat/right-rail/preview-edit-shortcut'
import { handlePreviewScrollKey } from '../chat/right-rail/preview-scroll-keys'
import { handleSubagentPopoverScrollKey } from '../chat/sidebar/portal/portal-subagent-popover'
import { openChatOfClosedPage, openSession, promoteSessionToMain } from '../open-session'
import {
  $workspaceIsPage,
  AGENTS_ROUTE,
  ARTIFACTS_ROUTE,
  CAPABILITIES_ROUTE,
  CRON_ROUTE,
  MESSAGING_ROUTE,
  navigateToWorkspacePage,
  NEW_CHAT_ROUTE,
  PROFILES_ROUTE,
  sessionRoute,
  SETTINGS_ROUTE
} from '../routes'
import { runNewSessionCommand } from '../session/new-session-command'

import { stepComposerReasoning, stepTileReasoning } from './step-reasoning'

function keybindYieldsToActiveLayer(event: KeyboardEvent, combo: string): boolean {
  if ($findInPage.get().active && findBarClaimsCombo(combo)) {
    return true
  }

  // CodeMirror's built-in Mod-/ command comments the selected file lines: yield before the
  // global `keybinds.openPanel` binding resolves.
  if (codeEditorClaimsCombo(event.target, typedCombo(event, combo))) {
    return true
  }

  // An in-flight drag owns Escape (HADESK-169): yield so dnd-kit / drag-session cancels the drag
  // without also aborting a running turn (`composer.cancel`). The open subagent popover owns it the
  // same way, so its dismissal never also answers a pending approval.
  return event.key === 'Escape' && !isTopEscapeLayer(ESCAPE_PRIORITY.subagentPopover - 1)
}

function handlePreComboKey(event: KeyboardEvent): boolean {
  if (heldFromOldChats(event)) {
    return true
  }

  if (switcherActive()) {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      closeSwitcher()

      return true
    }

    return false
  }

  return handleSubagentPopoverScrollKey(event) || handlePreviewScrollKey(event)
}

export interface KeybindRuntimeDeps {
  /** Gateway RPC requester for session-scoped model controls (reasoning). */
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  /** Open/close the command center overlay (sessions / system / usage). */
  toggleCommandCenter: () => void
  /** Drop to a fresh new-session draft. */
  startFreshSession: () => void
  /** Open a fresh session as a tab in the main zone (⌘T), leaving the primary. */
  openNewSessionTab: () => void
  /** Pin/unpin the active session. */
  toggleSelectedPin: () => void
  /** Archive the active session. */
  archiveSelectedSession: () => void
  /** Restore the most recently archived session (⌘Z outside text fields). */
  undoArchivedSession?: () => void
}

/** A handler returns `false` to decline the chord (see `passthrough`); any other
 *  return value (void, a navigate() promise, …) means it ran. */
type HandlerMap = Record<string, () => unknown>

const SWITCHER_MODIFIER_KEYS = new Set(['Alt', 'Control', 'Meta', 'Shift'])
/** Actions that open a search box outside the palette. */
const SEARCH_ACTIONS: ReadonlySet<string> = new Set(['session.focusSearch', 'view.findInPage'])

// A dialog that is open, not one animating closed (Radix flips data-state before its exit).
const OPEN_DIALOG = '[role="dialog"][data-state="open"],[role="alertdialog"][data-state="open"]'

function hasWordEraseModifier(event: KeyboardEvent): boolean {
  return IS_MAC ? event.metaKey && !event.ctrlKey : event.ctrlKey
}

/** The actions bound to `combo` that this window offers, or undefined when none. An action it does
 *  not offer (e.g. the statusbar toggle in the redesign) never claims its chord, so the key reaches
 *  the next action or the page untouched instead of being swallowed as a silent no-op. Nor does Edit
 *  in a text field, where it never runs. */
function offeredActionsFor(combo: string, target: EventTarget | null): string[] | undefined {
  const offered = $comboIndex
    .get()
    .get(combo)
    ?.filter(id => keybindActionAvailable(id) && !(id === 'view.editPreview' && isEditableTarget(target)))

  return offered?.length ? offered : undefined
}

const BARE_ARROWS: ReadonlySet<string> = new Set(['up', 'down', 'left', 'right'])

/** Whether the focused control keeps this key from the action bound to it. */
function focusKeepsKey(target: EventTarget | null, actionId: string, combo: string): boolean {
  if (actionId.startsWith('view.focusItem')) {
    // A menu or dialog has arrow keys of its own; the item actions only add other keys to it.
    if (BARE_ARROWS.has(combo) && openLayer()) {
      return true
    }

    // A radio or checkbox takes no text, so moving on from one works.
    if (isChoiceInput(target)) {
      return false
    }
  }

  return isEditableTarget(target) && !actionAllowedInInput(actionId, combo, isMessageBoxInput(target))
}

const MOVES_FOCUS = /^view\.(?:focusPane|focusItem|openItemMenu)/

/** The action ran, so the key is spent. One that moved the focus stops here: a chat row would also move
 *  itself on Alt+arrow, a tree step a second time, and a terminal send the chord to its shell. */
function takeKey(event: KeyboardEvent, actionId: string): void {
  event.preventDefault()

  if (MOVES_FOCUS.test(actionId)) {
    event.stopPropagation()
  }

  markKeybindHandled(event, actionId)
  recordAction(actionId, 'shortcut')
}

function typeIntoComposer(event: KeyboardEvent): void {
  const typeChar = typeToFocusChar(event)

  if (typeChar && composerFocusKeysAllowed(event, 'type')) {
    event.preventDefault()
    requestComposerFocus('active', { typeChar })
  }
}

// Mount once near the top of the app. Owns the single global keydown listener
// for every rebindable hotkey: it runs the matched action, or — while capture
// mode is active (edit overlay / panel rebind) — records the pressed combo.
export function useKeybinds(deps: KeybindRuntimeDeps): void {
  const navigate = useNavigate()
  const location = useLocation()
  const { resolvedMode, setMode } = useTheme()

  // Keep the latest closures without re-subscribing the listener.
  const handlersRef = useRef<HandlerMap>({})
  const commitSwitcherRef = useRef<() => void>(() => {})

  const profileSwitchHandlers: HandlerMap = {}

  // A tab key that lands on the WORKSPACE tab while a full page (skills /
  // messaging / artifacts / a plugin route) covers it must also route back to
  // the chat: the workspace pane is already the zone's active tab behind the
  // page, so fronting it alone changes nothing on screen and the key reads
  // dead. Mirrors `openSession`'s full-page rule — only a route change puts
  // the chat back.
  const leavePageForWorkspaceChat = (paneId: null | string) => {
    if (paneId === 'workspace' && $workspaceIsPage.get()) {
      const selected = $selectedStoredSessionId.get()

      navigate(selected ? sessionRoute(selected) : NEW_CHAT_ROUTE)
    }
  }

  for (let slot = 1; slot <= PROFILE_SLOT_COUNT; slot += 1) {
    // Unconditional: the ⌘1…⌘9 tab dispatch is view.tabSlot.N, which sits
    // ahead of this action on the same chord and passes through when no tab
    // strip is eligible (#92569).
    profileSwitchHandlers[`profile.switch.${slot}`] = () => {
      switchProfileToSlot(slot)
    }
  }

  const goToSession = (sessionId: null | string) => {
    if (sessionId) {
      openSession(sessionId, navigate)
    }
  }

  // ^N jumps straight to the Nth recent session and dismisses the switcher.
  const sessionSlotHandlers: HandlerMap = {}

  for (let slot = 1; slot <= SESSION_SLOT_COUNT; slot += 1) {
    sessionSlotHandlers[`session.slot.${slot}`] = () => {
      closeSwitcher()
      goToSession(slotSessionId(slot))
    }
  }

  // view.tabSlot.N: activate the Nth visible tab of the hovered / focused /
  // workspace zone (`activateTreeTabSlot`'s ladder). Declines when no rung is
  // a real tab strip, so the chord falls through to profile.switch.N.
  const tabSlotHandlers: HandlerMap = {}

  for (let slot = 1; slot <= TAB_SLOT_COUNT; slot += 1) {
    tabSlotHandlers[`view.tabSlot.${slot}`] = () => {
      const pane = activateTreeTabSlot(slot)

      if (!pane) {
        return false
      }

      leavePageForWorkspaceChat(pane)
    }
  }

  commitSwitcherRef.current = () => goToSession(commitOnCtrlUp())

  const stepSession = (direction: 1 | -1) => {
    onSwitcherTabDown()
    goToSession(openOrAdvanceSwitcher(direction))
  }

  // ⌃Tab cycles the hovered / focused zone's tab strip (chat, page, right side
  // panel, bottom tools); only a non-tabbed or sidebar-chrome target falls
  // through to the recent-session switcher. Landing on the workspace under a
  // full page routes back to the chat (same as view.tabSlot.1). Once a session
  // switch is pending (Ctrl still held, HUD not yet up), later taps keep
  // stepping sessions: the pointer drifting over a panel mid-hold must not
  // re-target the chord to that panel's strip.
  const cycleTab = (direction: 1 | -1) => {
    const pane = switcherActive() ? null : cycleTreeTabInFocusedZone(direction)

    if (pane) {
      leavePageForWorkspaceChat(pane)
    } else {
      stepSession(direction)
    }
  }

  const showFiles = () => {
    setFileBrowserOpen(true)
    setTerminalTakeover(false)
  }

  /** The narrow redesign's right sheet, the same target its button names: Overview while the
   *  right side is clear, the sheet on screen while it is up. The tool panel toggle returns false
   *  below wide, and without a workspace folder Files is not in the tree at all — so the old
   *  fallback sent ⌘J to the terminal, or revealed a sheet that could never mount. The redesign's
   *  one tool panel is the pinned Overview, so a clear side reveals that (healing a dismissed or
   *  chrome-hidden pane first, as the button does). */
  const toggleNarrowPortalRightSheet = () => {
    const overlay = $narrowOverlayPaneIds.get()
    const rightUp = overlay.size > 0 && !overlay.has(CHAT_SIDEBAR_PANE_ID)

    if (rightUp) {
      const [id = OVERVIEW_PANE_ID] = overlay
      togglePaneReveal(id, 'close')
      return
    }
    if ($routeCollapsedPanes.get().has(OVERVIEW_PANE_ID)) {
      return
    }

    const tree = $layoutTree.get()

    if (
      $dismissedPanes.get().has(OVERVIEW_PANE_ID) ||
      $hiddenTreePanes.get().has(OVERVIEW_PANE_ID) ||
      !tree ||
      !findGroupOfPane(tree, OVERVIEW_PANE_ID)
    ) {
      restoreTreePane(OVERVIEW_PANE_ID)
    }

    togglePaneReveal(OVERVIEW_PANE_ID, 'open')
  }

  const stepSessionReasoning = (direction: 1 | -1) =>
    ($focusedSessionIsTile.get() ? stepTileReasoning : stepComposerReasoning)(direction, deps.requestGateway)

  handlersRef.current = {
    'keybinds.openPanel': () => navigate(`${SETTINGS_ROUTE}?tab=keybinds`),

    'composer.focus': () => requestComposerFocus('active'),
    // Toggle the composer pill's live model dropdown (pane under the pointer,
    // else active composer); no chat surface on screen → the full dialog.
    'composer.modelPicker': () => {
      openForTyping(() => {
        if (!requestModelMenuToggle({ now: true })) {
          setModelPickerOpen(true)
        }
      })
    },
    'composer.voice': requestVoiceToggle,
    'composer.dictate': requestComposerDictation,
    'composer.reasoningUp': () => stepSessionReasoning(1),
    'composer.reasoningDown': () => stepSessionReasoning(-1),

    // On the Settings overlay, ⌘K scopes to settings search; the second press
    // (or Esc) still closes as usual via toggle.
    'nav.commandPalette': () => {
      if (!$commandPaletteOpen.get() && appViewForPath(location.pathname) === 'settings') {
        openCommandPalettePage('settings')

        return
      }

      toggleCommandPalette()
    },
    'nav.commandCenter': deps.toggleCommandCenter,
    'nav.settings': () => navigate(settingsEntryRoute(location)),
    'nav.profiles': () => navigate(PROFILES_ROUTE),
    'nav.capabilities': () => navigateToWorkspacePage(navigate, CAPABILITIES_ROUTE),
    'nav.messaging': () => navigateToWorkspacePage(navigate, MESSAGING_ROUTE),
    'nav.artifacts': () => navigateToWorkspacePage(navigate, ARTIFACTS_ROUTE),
    'nav.cron': () => navigate(CRON_ROUTE),
    'nav.agents': () => navigate(AGENTS_ROUTE),
    'nav.back': () => goBack(navigate, location),
    'nav.forward': historyForward,

    'session.new': () => {
      runNewSessionCommand(() => {
        deps.startFreshSession()
        window.dispatchEvent(new CustomEvent('hermes:new-session-shortcut'))
      })
    },
    'session.newTab': () => deps.openNewSessionTab(),
    'session.newWindow': () => void openNewWindow(),
    'session.next': () => cycleTab(1),
    'session.prev': () => cycleTab(-1),
    ...sessionSlotHandlers,
    ...tabSlotHandlers,
    'session.focusSearch': requestSessionSearchFocus,
    'session.togglePin': deps.toggleSelectedPin,
    'session.archive': deps.archiveSelectedSession,
    'session.undoArchive': () => deps.undoArchivedSession?.(),
    'conversation.scrollPageUp': () => requestThreadPageScroll(-1, $focusedStoredSessionId.get()),
    'conversation.scrollPageDown': () => requestThreadPageScroll(1, $focusedStoredSessionId.get()),
    // openWorktreeDialog resolves the target. There is no test for a repo
    // here, so the key works from a detached session that sits inside a
    // project, and not only from a session with a repo. When no repo is in
    // reach, openWorktreeDialog does nothing.
    'workspace.newWorktree': () => void openWorktreeDialog(),
    // ⌘O: native folder picker → open the folder as a project (upsert) with a
    // fresh session anchored there.
    'workspace.openFolder': () => void openFolderAsProject(),

    // Narrow-viewport reveal is handled inside the store toggles now.
    'view.toggleSidebar': toggleSidebarOpen,
    'view.cycleSidebarGrouping': cycleSidebarGrouping,
    // ⌘J toggles the physical right side — whatever column lives there in the
    // live tree (the Browser preview column, the files column). Falls back to
    // the terminal when nothing lives on the right (terminal-on-bottom).
    // The redesign's right side is its one tool panel (as the band's button, titlebar-controls.tsx);
    // below wide that panel is a sheet, and its target is Overview — not Files, which a window
    // without a workspace folder does not have in the tree.
    'view.toggleRightSidebar': () => {
      if (toggleDeveloperToolPanel()) {
        return
      }

      if ($portalShell.get() && $narrowViewport.get()) {
        toggleNarrowPortalRightSheet()
        return
      }

      if (layoutHasRightSide()) {
        toggleRightSide()
      } else {
        toggleTerminalPane()
      }
    },
    'view.toggleReview': toggleFocusedReview,
    'view.toggleStatusbar': () =>
      $portalShell.get() ? $showsAdvancedChrome.get() && togglePortalStatusBarOpen() : toggleStatusbarVisible(),
    'view.toggleProfileRail': toggleProfileRailVisible,
    'view.toggleSimpleMode': toggleSimpleMode,
    'view.toggleTabStrip': () => void toggleTargetZoneTabStrip(),
    'view.showFiles': showFiles,
    'view.showBrowser': toggleBrowserTab,
    'view.toggleHud': () => toggleHud(hudTargetSessionId()),
    'view.showTerminal': () => toggleTerminalPane(),
    // Create first so the pane's open-effect ensure sees a non-empty set and
    // doesn't also spawn one — net effect is exactly one fresh terminal.
    'view.newTerminal': () => {
      createTerminal()
      setTerminalTakeover(true)
      restoreExpandedPane()
    },
    // Switch / close only act while the terminal is actually ON SCREEN — ask
    // the tree, not the toggle store (which stays true behind a stacked
    // sibling tab or a minimized zone).
    'view.nextTerminal': () => $terminalOnScreen.get() && cycleTerminal(1),
    'view.prevTerminal': () => $terminalOnScreen.get() && cycleTerminal(-1),
    'view.closeTerminal': () => $terminalOnScreen.get() && closeActiveTerminal(),
    'view.flipPanes': togglePanesFlipped,
    'view.focusPaneLeft': () => focusNeighborPane('left'),
    'view.focusPaneRight': () => focusNeighborPane('right'),
    // With no pane above or below, the same keys walk the one in use.
    'view.focusPaneUp': () => focusNeighborPane('up') || movePaneItem('up'),
    'view.focusPaneDown': () => focusNeighborPane('down') || movePaneItem('down'),
    'view.focusItemUp': () => movePaneItem('up'),
    'view.focusItemDown': () => movePaneItem('down'),
    'view.focusItemLeft': () => movePaneItem('left'),
    'view.focusItemRight': () => movePaneItem('right'),
    'view.openItemMenu': openItemMenu,
    // ⌘W: close the focused tab (terminal / preview target / zone tree tab).
    // On the main tab with session tabs stacked, it shifts the next one in —
    // the loader navigates to that session's route (loads it into main). On
    // macOS the menu accelerator owns ⌘W and routes through the same
    // closeActiveTab via IPC (see use-desktop-integrations); this binding is
    // the Win/Linux path where ⌘W reaches the renderer directly.
    'view.closeTab': () => void closeActiveTab((id, owner) => promoteSessionToMain(id, navigate, owner)),
    'view.reopenTab': () => reopenLastClosedTile(chat => openChatOfClosedPage(chat, navigate)),
    'view.findInPage': () => {
      const view = appViewForPath(location.pathname)

      // Settings owns ⌘F: focus the page's own search when it has one, else
      // open the settings palette, so the chord never silently does nothing
      // there (and never reaches the browser's native find).
      if (view === 'settings') {
        if (!focusSettingsPageSearch()) {
          openCommandPalettePage('settings')
        }

        return
      }

      // Other overlays have their own search surfaces; chats keep the find bar.
      if (!isOverlayView(view)) {
        openForTyping(openFindBar)
      }
    },
    // ⌘G / ⌘⇧G are handled by the find bar's own capture-phase listener while
    // it is open (so they don't collide with `view.toggleReview`). These
    // registry handlers cover a user-assigned dedicated chord: stepping is a
    // no-op unless the bar is open with a query, so a bound key can't search
    // invisibly.
    'view.findNext': findNextMatch,
    'view.findPrevious': findPreviousMatch,
    'view.editPreview': editVisiblePreview,

    'appearance.toggleMode': () => setMode(resolvedMode === 'dark' ? 'light' : 'dark'),

    'profile.default': switchToDefaultProfile,
    ...profileSwitchHandlers,
    'profile.next': () => cycleProfile(1),
    'profile.prev': () => cycleProfile(-1),
    'profile.toggleAll': toggleShowAllProfiles,
    'profile.create': requestProfileCreate,
    'agents.new': requestNewAgent
  }

  // Plugins run built-in actions by id (`ctx.runAction`) through this same
  // table, read at call time, so a plugin run and a keypress share one handler
  // and rebinding the chord never changes what the plugin gets.
  useEffect(
    () =>
      registerBuiltinActionRunner(actionId => {
        const handler = handlersRef.current[actionId]

        if (!handler) {
          return false
        }

        // Run from a palette row, a search box could not keep focus: the row runs before the
        // palette closes, and its focus trap takes focus back. Close it first.
        if (SEARCH_ACTIONS.has(actionId) && $commandPaletteOpen.get()) {
          flushSync(closeCommandPalette)
        }

        handler()

        return true
      }),
    []
  )

  // A keyboard-driven overlay closing hands typing back to the composer: Radix
  // restores focus to the trigger (a toolbar button for the model pill), so
  // without this the Enter that committed a model also eats the next keystroke.
  // Deferred one frame and skipped when something else editable has claimed
  // focus, because a palette action can legitimately open a dialog or navigate
  // — the release must never steal focus from the surface it just opened.
  // Skipped too while focus is still in an open dialog (the compact composer's
  // controls sheet holds these pills): the composer is behind it.
  useEffect(
    () =>
      onReleaseTypingFocus(() =>
        requestAnimationFrame(() => {
          if (!isEditableTarget(document.activeElement) && !isFocusWithin(OPEN_DIALOG)) {
            requestComposerFocus('active')
          }
        })
      ),
    []
  )

  useEffect(trackKeyboardPane, [])

  useEffect(() => {
    const updateF12Ownership = () => {
      const hasF12Binding = [...$comboIndex.get().keys()].some(combo => combo === 'f12' || combo.endsWith('+f12'))
      window.hermesDesktop?.setF12ShortcutActive?.(hasF12Binding || $capture.get() !== null)
    }

    const stopBindings = $comboIndex.subscribe(updateF12Ownership)
    const stopCapture = $capture.subscribe(updateF12Ownership)

    return () => {
      stopBindings()
      stopCapture()
      window.hermesDesktop?.setF12ShortcutActive?.(false)
    }
  }, [])

  useEffect(() => {
    // Main claims plain F11 for fullscreen on Windows/Linux. The renderer owns
    // it instead whenever a saved binding wants it, a recording is in flight,
    // or the focused terminal is typing — otherwise F11 would be stolen from
    // all three. Focus moves are the only way the terminal case changes.
    const updateF11Ownership = () => {
      const hasF11Binding = $comboIndex.get().has('f11')
      const terminalFocused = isFocusWithin('[data-interactive-terminal]')

      window.hermesDesktop?.setF11ShortcutActive?.(hasF11Binding || $capture.get() !== null || terminalFocused)
    }

    const stopBindings = $comboIndex.subscribe(updateF11Ownership)
    const stopCapture = $capture.subscribe(updateF11Ownership)

    document.addEventListener('focusin', updateF11Ownership)
    document.addEventListener('focusout', updateF11Ownership)
    window.addEventListener('focus', updateF11Ownership)
    window.addEventListener('blur', updateF11Ownership)
    updateF11Ownership()

    return () => {
      stopBindings()
      stopCapture()
      document.removeEventListener('focusin', updateF11Ownership)
      document.removeEventListener('focusout', updateF11Ownership)
      window.removeEventListener('focus', updateF11Ownership)
      window.removeEventListener('blur', updateF11Ownership)
      window.hermesDesktop?.setF11ShortcutActive?.(false)
    }
  }, [])

  useEffect(() => {
    // The Linux main process forwards Ctrl/Cmd+F because some compositors grab
    // it before the renderer sees the keydown (#81727). Run the registered
    // action, so the IPC path and the chord share one Settings-aware handler.
    return window.hermesDesktop?.onOpenFindBarRequested?.(() => {
      handlersRef.current['view.findInPage']?.()
    })
  }, [])

  useEffect(() => {
    // Main echoes a shortcut the focused surface could not deliver to this
    // window: F12 Chromium claims, and plain F11 a preview guest holds while
    // this renderer owns it. Replay each through the same keydown dispatcher
    // as the page path, so a binding, a recording, or the terminal decides.
    const replayForwardedShortcut = (input: {
      alt?: boolean
      code?: string
      control?: boolean
      key: string
      meta?: boolean
      repeat?: boolean
      shift?: boolean
    }) => {
      const target = document.activeElement ?? document.body ?? document.documentElement
      target.dispatchEvent(
        new KeyboardEvent('keydown', {
          altKey: input.alt,
          bubbles: true,
          cancelable: true,
          code: input.code,
          ctrlKey: input.control,
          key: input.key,
          metaKey: input.meta,
          repeat: input.repeat,
          shiftKey: input.shift
        })
      )
    }

    const stopF12Shortcut = window.hermesDesktop?.onF12Shortcut?.(replayForwardedShortcut)

    // The guest's auto-repeats are swallowed in main; a repeat that still
    // arrives must not run the bound action a second time.
    const stopF11Shortcut = window.hermesDesktop?.onF11Shortcut?.(input => {
      if (!input.repeat) {
        replayForwardedShortcut(input)
      }
    })

    return () => {
      stopF12Shortcut?.()
      stopF11Shortcut?.()
    }
  }, [])

  // macOS's Edit menu no longer binds ⌘Z to a role; main asks this window
  // whether its archive undo should claim the chord. Only a pending restore
  // outside a text field does — everything else keeps native text undo.
  useEffect(() => {
    const publish = () => {
      window.hermesDesktop?.setArchiveUndoShortcutActive?.(
        $archiveUndoPending.get() && !isEditableTarget(document.activeElement)
      )
    }

    const stopPending = $archiveUndoPending.subscribe(publish)
    document.addEventListener('focusin', publish)
    document.addEventListener('focusout', publish)
    window.addEventListener('blur', publish)
    window.addEventListener('focus', publish)
    publish()

    return () => {
      stopPending()
      document.removeEventListener('focusin', publish)
      document.removeEventListener('focusout', publish)
      window.removeEventListener('blur', publish)
      window.removeEventListener('focus', publish)
      window.hermesDesktop?.setArchiveUndoShortcutActive?.(false)
    }
  }, [])

  useEffect(
    () =>
      window.hermesDesktop?.onUndoShortcut?.(source => {
        // Edit → Undo names the archive restore, not whatever owns ⌘Z now: a
        // reassigned archive chord or cleared undo binding must not decide what
        // the menu item does. Text focus and an active capture still keep it.
        if (source === 'menu') {
          if (!$capture.get() && !isEditableTarget(document.activeElement)) {
            handlersRef.current['session.undoArchive']?.()
          }

          return
        }

        // Main forwards the physical ⌘Z after this window claimed it. Replay it
        // through the same keydown dispatcher as the page path (as the F12
        // bridge above does), so a cleared/rebound chord and an active capture
        // are respected instead of firing the action unconditionally.
        const target = document.activeElement ?? document.body ?? document.documentElement
        target.dispatchEvent(
          new KeyboardEvent('keydown', {
            bubbles: true,
            cancelable: true,
            code: 'KeyZ',
            ctrlKey: !IS_MAC,
            key: 'z',
            metaKey: IS_MAC
          })
        )
      }),
    []
  )

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (isForwardedArrow(event)) {
        return
      }

      noteSwitcherKeyDown(event.code)

      // An active IME composition owns the keyboard. Windows Chinese IMEs
      // (Microsoft Pinyin, Sogou) use Ctrl+, as their punctuation-mode toggle,
      // so without this guard that keystroke ALSO matched `nav.settings` and
      // navigated away mid-word — unmounting the composer and destroying the
      // unsent draft (#41079). The draft stash below makes navigation safe;
      // this makes the IME keystroke not navigate at all.
      if (event.isComposing) {
        return
      }

      // Capture mode: the next real key becomes the binding. A bare
      // Backspace/Delete clears it (empty combos) so a shipped chord like the sidebar's mod+b
      // can be unbound. Escape cancels. Swallow everything so e.g. ⌘K rebinds
      // instead of opening the palette.
      const capturing = $capture.get()

      if (capturing) {
        event.preventDefault()
        event.stopPropagation()

        const step = captureStep(event.key, comboFromEvent(event))

        if (step.type === 'wait') {
          return
        }

        if (step.type === 'set') {
          setBinding(capturing, step.combos)
        } else {
          recordDislike('cancelled', 'keybind_capture')
        }

        endCapture()

        return
      }

      // While the session switcher is up, Esc abandons it (stay put) before any
      // combo dispatch — ⌃Tab keeps stepping through the existing handler.
      // Otherwise an open, focused, overflowing subagent popover owns bare
      // PageUp/PageDown even when an event arrives without a physical code.
      if (handlePreComboKey(event)) {
        return
      }

      const combo = comboFromEvent(event)

      if (!combo) {
        return
      }

      // The open find bar owns ⌘G / ⌘⇧G / Escape. Its own capture-phase
      // listener runs those actions; bail here so the registry doesn't ALSO
      // fire the action bound to the same combo (⌘G = view.toggleReview,
      // Escape = composer.cancel, which would abort a live turn). Both
      // listeners are on `window`, so stopPropagation in the bar can't
      // suppress this one — the dispatcher has to yield explicitly.
      if (keybindYieldsToActiveLayer(event, combo)) {
        return
      }

      if (handleApprovalKey(event)) {
        return
      }

      const actionIds = offeredActionsFor(combo, event.target)

      // Actions bound to the chord, in registration order. The first runs; a
      // `passthrough` action that declines hands the chord to the next.
      for (const actionId of actionIds ?? []) {
        if (focusKeepsKey(event.target, actionId, combo)) {
          return
        }

        // Soft `/` / Enter: gated so dialogs/buttons/terminal keep those keys.
        // Rebound chords fall through to the normal handler.
        if (actionId === 'composer.focus' && isComposerFocusSoftCombo(combo)) {
          if (!composerFocusKeysAllowed(event, combo)) {
            return
          }

          const typeChar = composerFocusSoftTypeChar(event, combo)
          event.preventDefault()
          requestComposerFocus('active', { typeChar })

          return
        }

        // The close-tab chord over a focused user terminal is the shell's word
        // erase (readline ^W). Main already claimed the default chord on
        // every platform (window-accelerator) and routes it through the IPC
        // rung above, so this guards the DEFAULT binding when it reaches the
        // dispatcher anyway, plus a chord rebound onto another key with the
        // same bare shape. Returning without preventDefault hands the key to
        // xterm, whose data handler writes the ^W byte to the PTY. Read-only
        // agent mirrors carry only [data-terminal], so they keep close. A
        // browser tab's ⌃⌘W is the close chord itself, not ^W.
        if (
          actionId === 'view.closeTab' &&
          event.key.toLowerCase() === 'w' &&
          hasWordEraseModifier(event) &&
          !event.altKey &&
          !event.shiftKey &&
          isFocusWithin('[data-interactive-terminal]')
        ) {
          return
        }

        // Built-in handlers first (they carry React context); contributed
        // actions bring their own `run` through the registry.
        const handler = handlersRef.current[actionId] ?? contributedKeybindHandler(actionId)

        if (!handler) {
          return
        }

        if (handler() === false && keybindAction(actionId)?.passthrough) {
          continue
        }

        takeKey(event, actionId)

        return
      }

      // A printable no action took → type-to-focus. Bound chords (shift+n, …) win above.
      typeIntoComposer(event)
    }

    // Mac-app-switcher commit: lifting Ctrl with the overlay open lands on the
    // highlighted session. A window blur (Cmd+Tab away mid-switch) cancels so
    // the overlay never gets stranded waiting for a keyup that never comes.
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.key === 'Enter' || event.key === 'Escape') {
        releaseApprovalKey()
      }

      // The cycle chord is ⌃Tab natively but Alt+] / ⌃⌘] in a browser tab:
      // releasing its step key ends the hold, and releasing the last
      // non-Shift modifier commits.
      if (!SWITCHER_MODIFIER_KEYS.has(event.key)) {
        onSwitcherTabUp(event.code)
      } else if (event.key !== 'Shift' && !event.ctrlKey && !event.altKey && !event.metaKey) {
        commitSwitcherRef.current()
      }
    }

    const onBlur = () => {
      releaseApprovalKey()

      if (switcherActive()) {
        closeSwitcher()
      }
    }

    // Swallow trailing contextmenu after Ctrl+click commit (Electron main menu).
    const onContextMenu = (event: MouseEvent) => {
      if ($switcherOpen.get() || switcherJustClosed()) {
        event.preventDefault()
        event.stopPropagation()
      }
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })
    window.addEventListener('keyup', onKeyUp, { capture: true })
    window.addEventListener('blur', onBlur)
    window.addEventListener('contextmenu', onContextMenu, { capture: true })
    // Paste twin of type-to-focus: ⌘V on non-editable chrome routes the
    // clipboard (text AND images) into the active composer. Bubble phase so
    // editables' own paste handlers run first and mark the event handled.
    window.addEventListener('paste', handleWindowPaste)
    // ⌘/Ctrl+L moves focus to the composer. Bubble phase so capture-phase
    // claimants run first; the priority ladder lives in focus-chord.ts.
    window.addEventListener('keydown', handleComposerFocusChord)

    return () => {
      window.removeEventListener('keydown', onKeyDown, { capture: true })
      window.removeEventListener('keyup', onKeyUp, { capture: true })
      window.removeEventListener('blur', onBlur)
      window.removeEventListener('contextmenu', onContextMenu, { capture: true })
      window.removeEventListener('paste', handleWindowPaste)
      window.removeEventListener('keydown', handleComposerFocusChord)
    }
  }, [])
}
