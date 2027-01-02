/**
 * PREVIEW ACT — performs the agent's interactions inside the preview pane's
 * guest page, so `drive_preview` drives whatever web app is open in the in-app
 * browser.
 *
 * The guest page is out-of-process; nothing here can touch its DOM directly.
 * Two separate channels reach it, and the split matters:
 *
 *   - `executeJavaScript` injects the engine SOURCE (see
 *     lib/preview-act/act-in-page.ts's self-containment contract) to RESOLVE
 *     and READ — turn 'btn-sign-in' into a node, measure it, inventory the
 *     page. It is parked on a window global alongside the book of handles so
 *     they survive between calls, and it vanishes with the page, so a
 *     navigation retires them and the engine reports that instead of acting on
 *     the wrong node.
 *   - `sendInputEvent` (preview-drive.ts) does the ACTING, as real Chromium
 *     input. Script can only dispatch synthetic events, which the page can tell
 *     apart and which never move the browser's own hover or focus target.
 *
 * Panes with no input channel — a remote HTML preview — fall back to the
 * engine's synthetic events, which is worse but still works.
 *
 * A mutating action settles briefly and returns a fresh inventory, so the
 * click → re-read → click loop costs one round trip instead of two.
 *
 * Dynamic-imported by the gateway event handler so the engine payload stays
 * out of the boot path.
 */

import { hostHas } from '@/lib/host-capabilities'
import { actEngineSource, type PreviewActAction, type PreviewActResult } from '@/lib/preview-act/act-in-page'
import { watchInPage } from '@/lib/preview-act/watch-in-page'
import { PAGE_STAYED, takeHeldByPage } from '@/lib/preview-leave'
import { noteAgentTouch } from '@/lib/preview-touch'
import { isOffscreenRequest, previewAccess } from '@/store/preview'
import type { PreviewOwner } from '@/store/preview-ownership'

import { activePreviewTabFor } from './preview-active-tab'
import {
  clearCharsBack,
  clickAt,
  deleteSelection,
  glideTo,
  pointerPlaced,
  pressControlKey,
  pressKey,
  selectAll,
  typeText,
  undoChord,
  wheelBy
} from './preview-drive'
import { activePreviewInput, type PreviewInputHandle } from './preview-input'
import { activePreviewNav, type PreviewNavHandle } from './preview-nav'
import { activePreviewScriptRunner, previewDocumentOf, type PreviewScriptRunner } from './preview-script-runner'

/** Verbs the pane owns; a guest page cannot drive its own history. */
const NAV_ACTIONS = ['back', 'forward', 'reload'] as const satisfies readonly (keyof PreviewNavHandle)[]

/** How long a click/type is given to land before the page is re-inventoried.
 *  Long enough for a framework re-render, short enough not to stall the turn.
 *  A render that misses this window is not lost — the NEXT action re-reads the
 *  page anyway, so the cost of being early is a slightly stale inventory, not a
 *  wrong one. That trade is worth several hundred ms on every single step. */
const SETTLE_MS = 220

/** Let a focus/click-triggered re-render COMMIT before aiming a select-all at
 *  the field. The whole bug is that select-all fired against the node the
 *  re-render was about to replace, so its selection died and typing appended.
 *  Short on purpose — the verify + backspace fallback below catches a render
 *  that outlives this window. */
const TYPE_RENDER_SETTLE_MS = 120

/** How many deterministic backspace-clear passes before giving up instead of
 *  typing into a field we could not empty. Bounded so a pathological page
 *  cannot stall the turn. */
const TYPE_CLEAR_ATTEMPTS = 2

const TYPE_FAILED_CLEAR =
  'The field kept refilling while it was being cleared, so nothing was typed — ' +
  'typing would only append to its old value. Click it again and retype, or set the value directly.'

const waitMs = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/** One deadline for a whole action, its script trips and page waits together.
 *  The gateway gives an action 10 seconds until the app has answered one, and
 *  then says that no app is there, even when the click was made. A page that is
 *  going away never answers, so something has to end the wait. */
const ACT_TIMEOUT_MS = 8_000

/** Typing a long text outlasts that by itself; reading the page back after it
 *  still gets this long. */
const LAST_READ_MS = 1_000

/** How long to wait for a page that an action opened, before answering without
 *  it. */
const OPENING_MS = 5_000

/** How often a waiting action looks at which document its page is on. */
const DOCUMENT_POLL_MS = 25

/** Which document the page being driven is on. */
type DocumentNow = () => ReturnType<typeof previewDocumentOf>

/** Verbs that get the look-then-act treatment: locate the target, walk the
 *  pointer there, then send real input. Actions with no single target (scroll,
 *  elements) are absent and skip it. */
const DRIVEN: readonly string[] = ['click', 'hover', 'press', 'type']

const UNDO_LIMIT = 8

type LastEdit = {
  after: string
  cell: boolean
  previous: string
  ref?: string
  scripted: boolean
  secret: boolean
  selector?: string
  url: string
}

const lastEdits = new Map<string, LastEdit>()
let activeEditTab = ''

/** Verbs that put the mouse button down, and so are the only ones the pointerdown
 *  witness can speak to. `press` and `hover` never click, so demanding a witness
 *  from them would report every one of them as a failure. */
const CLICKS: readonly string[] = ['click', 'type']

/** What did not happen, for a target the pointer cannot reach. */
const UNDONE = new Map([
  ['click', 'clicked'],
  ['hover', 'hovered'],
  ['press', 'pressed'],
  ['type', 'typed']
])

const NOTHING_OPEN = 'No page is open in the in-app browser. Open one with desktop_preview (action=open) first.'

/** The Webapp shows pages in a frame, which the browser keeps the app out of. */
const IN_A_FRAME =
  'A page is open, but this chat is shown in the Webapp, where pages can be shown and not read or operated. Use your own browser tools, or ask the user to open this chat in the Hermes Desktop app.'

const nothingToDrive = (owner: PreviewOwner | undefined): string =>
  !hostHas('webviewPreview') && activePreviewTabFor(owner)?.target.kind === 'url' ? IN_A_FRAME : NOTHING_OPEN

/** How long a page is given to say that it wants to stay. */
const STAY_ANSWER_MS = 400

const NAVIGATED =
  'The page stopped answering right after — it is probably navigating or still loading. Do not repeat the action; call elements to see where you landed.'

/** A script that never answered: it may or may not have run. */
const UNCONFIRMED =
  'The page did not answer in time, so it is not known whether this was done. It may still be loading. Call elements to see the page before you repeat it.'

/** The page was replaced under a script that had not answered yet. */
const CHANGED = 'The page changed before this ran, so it was not done'

/** Locate never returned, so the pointer was not sent. That is not a
 *  navigation: nothing this action did could have moved the page. */
const UNANSWERED =
  'The page did not answer in time, so no input was sent. Call elements to see whether it is still the same page.'

/** The menu a click opens is not part of the page, so no ref can reach it. */
const DROPDOWN_MENU = "This dropdown's menu is outside the page. To choose, use type with the option's text."

/** Nothing was sent: the chat went away while its page was waking. */
const CHAT_CLOSED = 'The chat was closed before the action started.'

/** A page used through another chat's pin stopped being shared mid-action. */
const NO_LONGER_SHARED =
  'Stopped: this page belongs to another chat and is no longer shared with this one, because the user moved to another chat or unpinned it. Input already sent stays. Open a page of your own to go on.'

/** A fingerprint of the overlay's source, so the guest page can tell that the
 *  code it is running has changed underneath it.
 *
 *  It needs one because the overlay memoizes its own chrome: the cursor, the
 *  lock frame and the scan line are built ONCE per page and then reused, so an
 *  edit to any of their styles lands in the injected source, gets injected, and
 *  changes nothing — the layers it would have styled were built by the previous
 *  version and are still on the page. In dev that reads as "HMR didn't pick up
 *  my CSS"; in production it is a long-lived tab pinned to whichever build first
 *  touched it, across an app upgrade.
 *
 *  Content-addressed rather than a length or a version literal: the change that
 *  exposed this was one hex colour for another, which is byte-for-byte the same
 *  length, and a hand-maintained version is a step someone forgets. */
const WATCH_TAG = (() => {
  const source = watchInPage.toString()
  let hash = 5381

  for (let i = 0; i < source.length; i++) {
    hash = ((hash << 5) + hash + source.charCodeAt(i)) | 0
  }

  return hash
})()

/** Injected once per page: the engine, the overlay, and the two helpers every
 *  script below shares. Idempotent — re-running it on a live page is a no-op. */
const preamble = () => `  var w = window;
  // Reassigned on every trip rather than cached behind a guard: the source is in
  // this payload either way, so the guard saved nothing and pinned a long-lived
  // tab to whichever build first touched it. The holder is the exception — it
  // carries the aimed element from the locate trip to the act trip.
  w.__hermesActHolder = w.__hermesActHolder || {};
  w.__hermesAct = ${actEngineSource()};
  w.__hermesWatch_fn = (${watchInPage.toString()});
  w.__hermesWatchTag = ${WATCH_TAG};
  var holder = w.__hermesActHolder;
  var act = function (a) { return w.__hermesAct(document, holder, a); };
  var watch = function (stage, label) {
    try { w.__hermesWatch_fn(document, holder, stage, label); } catch (err) {}
  };
  var wait = function (ms) { return new Promise(function (resolve) { setTimeout(resolve, ms); }); };
  // Sit out a smooth scroll so the pointer is aimed at a target that has stopped
  // moving. A scroll that never started fires no scrollend, so only wait on one
  // we can actually see happening; capture catches nested scrollers, whose
  // scrollend does not bubble.
  var restAfterScroll = function () {
    return new Promise(function (resolve) {
      var sc = document.scrollingElement || document.documentElement;
      var x0 = sc ? sc.scrollLeft : 0;
      var y0 = sc ? sc.scrollTop : 0;
      requestAnimationFrame(function () {
        if (!sc || (sc.scrollLeft === x0 && sc.scrollTop === y0)) { return resolve(); }
        var done = false;
        var finish = function () {
          if (done) { return; }
          done = true;
          document.removeEventListener('scrollend', finish, true);
          clearTimeout(timer);
          resolve();
        };
        var timer = setTimeout(finish, 350);
        document.addEventListener('scrollend', finish, true);
      });
    });
  };`

/** Bring the target on screen, mark it, and report where it came to rest. */
function buildLocateScript(action: PreviewActAction, focus: boolean): string {
  const locate = { focus, kind: 'locate', ref: action.ref, selector: action.selector }

  return `(function () {
${preamble()}
  var locate = ${JSON.stringify(locate)};
  var found = act(locate);
  if (!found.success) { return Promise.resolve(JSON.stringify(found)); }
  watch('aim');
  // Arm a witness for the real input that is about to arrive. Without it a
  // click that never reached the page is indistinguishable from one the page
  // ignored, and the agent would report success either way.
  w.__hermesHit = null;
  // A press inside a frame is only seen by that frame's own document.
  [document].concat(holder.aimed.ownerDocument === document ? [] : holder.aimed.ownerDocument).forEach(function (seenBy) {
    seenBy.addEventListener('pointerdown', function (e) {
      w.__hermesHit = { tag: e.target ? e.target.tagName : '?', trusted: e.isTrusted === true };
    }, { capture: true, once: true });
  });
  // Measure again once the scroll has stopped: real input is aimed at a fixed
  // viewport coordinate, so it has to be where the target ENDS UP.
  return restAfterScroll().then(function () {
    var settled = act(locate);
    var best = settled.success ? settled : found;
    var at = best.point;
    // Last line of defence before the pointer is sent somewhere real. An element
    // that is still outside the viewport after we scrolled to it is hidden, not
    // placed, and aiming at it would drive the cursor off into a corner and
    // click whatever happens to be under that coordinate.
    // Says which of the two is at fault: a bare "still off-screen" was read as
    // the pane being parked, and the agent gave up on a page that had answered.
    if (at && (at.x < 0 || at.y < 0 || at.x > window.innerWidth || at.y > window.innerHeight)) {
      return JSON.stringify({
        error: 'That target is hidden: after scrolling to it, it is still outside the page view. The page itself is live and answering, so the target is the problem, not the browser pane. Call elements again and act by one of those refs.',
        success: false
      });
    }
    return JSON.stringify(best);
  });
})()`
}

/** The element that really holds focus, as source for the page scripts:
 *  `document.activeElement` stops at the host of a shadow root and at a frame. */
const FOCUSED_ELEMENT = `(function () {
  var at = document.activeElement;
  for (var inner = at; inner; ) {
    at = inner;
    var tree = at.shadowRoot || (/^I?FRAME$/.test(at.tagName) && at.contentDocument);
    inner = tree ? tree.activeElement : null;
  }
  return at;
})()`

/** Wait for the keyboard focus that the host has just given the page to arrive.
 *
 *  Chromium does that in two steps: the frame that had the focus last gets it
 *  back, then the top window takes it from that frame. A click between the two
 *  focuses a field in a frame and the second step takes the focus off it again,
 *  so the click has to come after both. With `keep` there is no click to come:
 *  the target had the focus already, and gets it back if the transfer left
 *  nothing focused. A control that the page passed the focus on to keeps it. */
const buildFocusArrivalScript = (keep: boolean) => `(async function () {
  // hermes-focus-arrival
  var pause = function (ms) { return new Promise(function (resolve) { setTimeout(resolve, ms); }); };
  for (var left = 25; left > 0; left--) {
    var at = document.activeElement;
    while (at && at.shadowRoot && at.shadowRoot.activeElement) { at = at.shadowRoot.activeElement; }
    if (document.hasFocus() && !(at && /^I?FRAME$/.test(at.tagName))) { break; }
    await pause(20);
  }
  var aimed = ${keep} && window.__hermesActHolder && window.__hermesActHolder.aimed;
  var idle = function (el) { return !el || /^(BODY|HTML|I?FRAME)$/.test(el.tagName); };
  if (aimed) {
    if (idle(${FOCUSED_ELEMENT})) {
      // A frame remembers which of its controls had the focus.
      var own = aimed.ownerDocument.activeElement;
      while (own && own.shadowRoot && own.shadowRoot.activeElement) { own = own.shadowRoot.activeElement; }
      (idle(own) ? aimed : own).focus({ preventScroll: true });
    }
    // A page that passes the focus on does so once it has drawn.
    await pause(50);
  }
  return JSON.stringify({ success: true });
})()`

/** After the locate click: the located editable must itself be
 *  document.activeElement. A click that only mounts the editor leaves focus
 *  on body, and the characters that follow would be page input. */
function buildFocusProbeScript(): string {
  return `(function () {
${preamble()}
  // hermes-focus-probe
  var aimed = holder.aimed;
  var tag = aimed && aimed.tagName ? aimed.tagName : '';
  var editable = !!(aimed && (aimed.isContentEditable === true || tag === 'INPUT' || tag === 'TEXTAREA'));
  // The click travels apart from this script and can land after it, most of
  // all the first one into a frame. Give it a moment before saying it missed.
  var look = function (left) {
    var active = ${FOCUSED_ELEMENT};
    var focused = editable && !!active && (active === aimed || aimed.contains(active));
    if (editable && !focused && left > 0) { return wait(30).then(function () { return look(left - 1); }); }
    return Promise.resolve(JSON.stringify({
      focused: focused,
      success: true,
      tag: active && active.tagName ? active.tagName : ''
    }));
  };
  return look(15);
})()`
}

/** Before any key in the grid-cell path: the active element must be the aimed
 *  cell, inside it, or an editor overlay that can be tied to that cell. A page
 *  posing as a cell must not divert F2, Delete, or typed text into another
 *  field. */
function buildCellFocusScript(): string {
  return `(function () {
${preamble()}
  // hermes-cell-focus
  var cell = holder.aimed;
  var active = document.activeElement;
  var tag = active && active.tagName ? active.tagName : '';
  var secret = function (el) {
    if (!el || !el.getAttribute) { return false; }
    if (el.closest && el.closest('[data-secret]')) { return true; }
    var type = (el.getAttribute('type') || '').toLowerCase();
    var auto = (el.getAttribute('autocomplete') || '').toLowerCase();
    return type === 'password' || auto.indexOf('password') !== -1;
  };
  var tied = false;
  var cellFocused = false;
  var editorOpen = false;
  var isEditor = function (el) {
    if (!el) { return false; }
    var name = el.tagName || '';
    return name === 'INPUT' || name === 'TEXTAREA' || el.isContentEditable === true;
  };
  // A Handsontable capture textarea stays in the DOM, and can keep focus, while
  // its holder is ht_editor_hidden. That is not an open editor: select-all there
  // selects the grid, and Delete can clear every cell.
  var editorShown = function (el) {
    if (!isEditor(el) || el.disabled) { return false; }
    if (el.closest && el.closest('.ht_editor_hidden')) { return false; }
    var holderEl = el.closest && el.closest('.handsontableInputHolder');
    if (holderEl) {
      var hs = window.getComputedStyle(holderEl);
      if (hs && (hs.opacity === '0' || hs.display === 'none' || hs.visibility === 'hidden')) { return false; }
    }
    var style = window.getComputedStyle(el);
    if (style && (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0')) { return false; }
    var rect = el.getBoundingClientRect();
    return !!(rect && rect.width >= 2 && rect.height >= 2);
  };
  if (cell && active && !secret(active) && !secret(cell)) {
    cellFocused = active === cell || cell.contains(active);
    if (cellFocused) {
      tied = true;
    } else if (isEditor(active) && !secret(active)) {
      var ids = ((cell.getAttribute('aria-owns') || '') + ' ' + (cell.getAttribute('aria-controls') || '')).trim().split(/\\s+/);
      if (active.id && ids.indexOf(active.id) !== -1) {
        tied = true;
      } else {
        var grid = cell.closest('[role="grid"], [role="treegrid"], .ag-root-wrapper, .ag-root, .ht-root-wrapper, .ht-wrapper') || cell.closest('table');
        var selected = cell.getAttribute('aria-selected') === 'true' ||
          /(^|\\s)(ag-cell-focus|ag-cell-inline-editing|current)(\\s|$)/.test(cell.className || '');
        if (grid && selected && grid.contains(active) && grid.contains(cell)) {
          var a = cell.getBoundingClientRect();
          var b = active.getBoundingClientRect();
          tied = !(b.right < a.left || b.left > a.right || b.bottom < a.top || b.top > a.bottom);
        }
      }
    }
    editorOpen = tied && editorShown(active);
  }
  // A control that was already in the cell is not a grid editor opened for
  // this edit. Enter on it can submit the form that owns it.
  var permanent = !!(cell && active && cell.contains(active) &&
    (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') &&
    !(cell.classList && cell.classList.contains('ag-cell-inline-editing')) &&
    !(active.closest && active.closest('.ag-cell-inline-editing, .ag-popup-editor, .handsontableInputHolder')));
  var formOwned = !!(active && active.form);
  var gridEditor = editorOpen && !permanent && active !== cell && active.isContentEditable !== true;
  return Promise.resolve(JSON.stringify({
    cellFocused: cellFocused,
    editorOpen: editorOpen,
    focused: tied,
    formOwned: formOwned,
    gridEditor: gridEditor,
    permanent: permanent,
    success: true,
    tag: tag
  }));
})()`
}

function buildCellReadScript(expected: string): string {
  return `(function () {
${preamble()}
  // hermes-cell-read
  var el = holder.aimed;
  if (!el) { return JSON.stringify({ success: false }); }
  var control = el;
  if (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA') {
    var inner = el.querySelector && el.querySelector('input, textarea');
    if (inner && !(el.classList && el.classList.contains('ag-cell-inline-editing'))) { control = inner; }
  }
  var secret = !!(control.closest && control.closest('[data-secret]')) ||
    ((control.getAttribute('type') || '').toLowerCase() === 'password');
  var value = '';
  if (control.tagName === 'INPUT' || control.tagName === 'TEXTAREA') { value = String(control.value || ''); }
  else { value = el.textContent || ''; }
  var want = ${JSON.stringify(expected)};
  return JSON.stringify({
    match: String(value).trim() === String(want).trim(),
    secret: secret,
    success: true,
    value: secret ? '' : value
  });
})()`
}

function buildCellNeighbourScript(remember: boolean): string {
  return `(function () {
${preamble()}
  // hermes-cell-neighbours
  var cell = holder.aimed;
  if (!cell) { return JSON.stringify({ success: false }); }
  var root = cell.closest('[role="grid"], [role="treegrid"], .ag-root-wrapper, .ag-root, .ht-root-wrapper, .ht-wrapper, table') || cell.parentElement;
  var nodes = root ? root.querySelectorAll('td, th, [role="gridcell"], [role="cell"]') : [];
  var parts = [];
  for (var i = 0; i < nodes.length; i++) {
    if (nodes[i] === cell || cell.contains(nodes[i])) { continue; }
    parts.push(String(nodes[i].textContent || ''));
  }
  var now = parts.join('\\u0001');
  if (${remember ? 'true' : 'false'}) {
    holder.neighbours = now;
    return JSON.stringify({ changed: false, success: true });
  }
  return JSON.stringify({ changed: holder.neighbours !== now, success: true });
})()`
}

/** Put up a mark that outlives the action that made it. Every other cue on the
 *  overlay retires on a timer, which is right for narrating a click and no use
 *  at all for holding a finding on screen while the agent keeps working. */
function buildPinScript(action: PreviewActAction, label: string): string {
  const locate = { kind: 'locate', ref: action.ref, selector: action.selector }

  return `(function () {
${preamble()}
  var found = act(${JSON.stringify(locate)});
  if (!found.success) { return JSON.stringify(found); }
  watch('pin', ${JSON.stringify(label)});
  return JSON.stringify({ acted: 'pinned ' + String(found.acted || 'it').replace(/^looking at /, ''), success: true });
})()`
}

/** Freeze the whole visible field as marks. Needs a fresh inventory first, so
 *  the overlay has both the field to draw and the refs to number it by. */
function buildHoldScript(): string {
  return `(function () {
${preamble()}
  var found = act({ kind: 'elements' });
  if (!found.success) { return JSON.stringify(found); }
  watch('hold');
  found.acted = 'held the field';
  return JSON.stringify(found);
})()`
}

/** Rattle through the field one box at a time. Needs a fresh inventory for the
 *  overlay to pick from, and nothing else — the page is never touched. */
function buildStrobeScript(): string {
  return `(function () {
${preamble()}
  var found = act({ kind: 'elements' });
  if (!found.success) { return JSON.stringify(found); }
  watch('strobe');
  found.acted = 'strobed the field';
  return JSON.stringify(found);
})()`
}

/** Take one mark down, or — with nothing to aim at — all of them. */
function buildUnpinScript(action: PreviewActAction): string {
  const locate = { kind: 'locate', ref: action.ref, selector: action.selector }
  const one = !!(action.ref || action.selector)

  return `(function () {
${preamble()}
${
  one
    ? `  var found = act(${JSON.stringify(locate)});
  if (!found.success) { return JSON.stringify(found); }
  var gone = 'unpinned ' + String(found.acted || 'it').replace(/^looking at /, '');`
    : `  holder.aimed = null;
  var gone = 'cleared every pin';`
}
  watch('unpin');
  return JSON.stringify({ acted: gone, success: true });
})()`
}

const ANNOTATION_SCRIPTS = new Map<string, (action: PreviewActAction) => string>([
  ['pin', action => buildPinScript(action, action.text || '')],
  ['unpin', buildUnpinScript],
  ['hold', buildHoldScript],
  ['strobe', buildStrobeScript]
])

/** Mark the hit, let the page react, and hand back a fresh inventory. */
function buildFinishScript(settleMs: number, full = false): string {
  return `(function () {
${preamble()}
  watch('strike');
  return wait(${settleMs}).then(function () {
    // A rescan that throws must still answer — an unresolved promise here costs
    // the whole bridge deadline.
    try {
      var out = act({ kind: 'elements', full: ${full} });
      watch('sweep');
      // Navigation replaces the armed witness; a missed click leaves it present but null.
      out.navigated = !Object.prototype.hasOwnProperty.call(w, '__hermesHit');
      out.hit = w.__hermesHit || null;
      return JSON.stringify(out);
    } catch (err) {
      return JSON.stringify({ note: 'The page changed before it could be re-read: ' + err, success: true });
    }
  });
})()`
}

/** The no-real-input fallback: the engine itself acts, or reads.
 *
 *  Both reads mark the field — the explicit `elements` call and the re-read
 *  every other verb does on its way out — so the page is marked after every
 *  single action rather than only when the agent asks for an inventory outright.
 *  They mark it differently, though, and the difference is what each one MEANS:
 *  an outright `elements` is the agent reading the whole page, which is the
 *  moment worth showing, so it strobes. The re-read after a click is
 *  housekeeping, and strobing there would put five seconds of noise between
 *  every step of a task, so it sweeps. */
function buildScriptedScript(action: PreviewActAction): string {
  return `(function () {
${preamble()}
  var result = act(${JSON.stringify(action)});
  ${action.kind === 'elements' ? "if (result.success) { watch('strobe'); }" : ''}
  return JSON.stringify(result);
})()`
}

/** Let the page react to what the engine did, and read it again. */
function buildRereadScript(settleMs: number): string {
  return `(function () {
${preamble()}
  return wait(${settleMs}).then(function () {
    try {
      var after = act({ kind: 'elements' });
      watch('sweep');
      return JSON.stringify(after);
    } catch (err) {
      return JSON.stringify({ note: 'The page changed before it could be re-read: ' + err, success: true });
    }
  });
})()`
}

/** Report what is focused and would receive keystrokes: its text length and
 *  whether it is a text control (INPUT, TEXTAREA, or contenteditable). Read
 *  AFTER the click so it reflects the node the click's re-render actually left
 *  in place, not the pre-render one. Standalone (no preamble/engine) because it
 *  only reads `document.activeElement`, which is exactly who receives keys.
 *  Contenteditable has no selectionStart, so keying off that skipped the clear
 *  check and typing appended. */
function buildFieldStateScript(): string {
  return `(function () {
    try {
      var el = ${FOCUSED_ELEMENT};
      if (!el) { return JSON.stringify({ success: true, field: false, len: -1 }); }
      var value = '';
      var field = false;
      try {
        if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
          value = String(el.value || '');
          field = true;
        } else if (el.isContentEditable) {
          value = el.textContent || '';
          field = true;
        }
      } catch (e) {}
      return JSON.stringify({
        success: true,
        field: field,
        len: value.length
      });
    } catch (err) {
      return JSON.stringify({ success: false });
    }
  })()`
}

/** True selection-bearing field state, or 'unknown' when it is not readable
 *  (focus elsewhere, or a control with no value/selection API). */
type FieldState = { ok: false } | { ok: true; field: false } | { ok: true; field: true; len: number }

async function readField(run: PreviewScriptRunner): Promise<FieldState> {
  const trip = await runJson(run, buildFieldStateScript())

  if (trip.kind !== 'answered' || !trip.result.success) {
    return { ok: false }
  }

  const r = trip.result as unknown as { field: boolean; len: number }

  return r.field ? { ok: true, field: true, len: r.len } : { ok: true, field: false }
}

/** Replace the focused field's whole value with `text`. Returns an error string
 *  if the field could not be cleared, so the caller can FAIL rather than let
 *  typing append to stale content. */
async function replaceExisting(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  signal?: AbortSignal,
  field?: 'rich' | 'text'
): Promise<{ error?: string; typed: number }> {
  // (a) Settle after the focus click: let the controlled input's re-render
  //     finish mounting/rebuilding its node before we try to select that node.
  await waitMs(TYPE_RENDER_SETTLE_MS)

  for (let attempt = 0; attempt <= TYPE_CLEAR_ATTEMPTS; attempt++) {
    // Select-all does not empty a field: it only highlights the value. Delete
    // then removes that selection in one trusted key, instead of End plus one
    // Backspace per character (the old fallback, which a real browser always
    // took because length stays the same after select-all).
    await selectAll(input)
    await deleteSelection(input)

    const state = await readField(run)

    // Can't confirm the field (or it isn't a text control): trust the
    // select-all + Delete the way a person would, then type.
    if (!state.ok || !state.field) {
      break
    }

    if (state.len === 0) {
      break
    }

    // Still holding text: the selection was lost to a re-render, or Delete
    // did not land. Give up only after every deterministic clear has failed.
    if (attempt === TYPE_CLEAR_ATTEMPTS) {
      return { error: TYPE_FAILED_CLEAR, typed: 0 }
    }

    // Last resort: End + one Backspace per remaining character.
    await clearCharsBack(input, state.len)
  }

  return { typed: await typeText(input, text, signal, field) }
}

/** Set a focused field's value directly through its own DOM setter — no
 *  keystrokes. This is the fallback for inputs a money/number/date mask makes
 *  hostile to real typing: the mask keeps re-applying its own formatting, so
 *  select-all and even End+Backspace never produce an empty field. Assigning
 *  through the native prototype setter (as the scripted engine does) commits
 *  the value in a way controlled React inputs accept, then dispatches input +
 *  change so the page records it. */
function buildDirectSetScript(text: string): string {
  return `(function () {
    try {
      var el = ${FOCUSED_ELEMENT};
      if (!el) { return JSON.stringify({ success: false, error: 'no focused field' }); }
      var setVal = null;
      if (el.tagName === 'TEXTAREA') { setVal = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set; }
      else if (el.tagName === 'INPUT') { setVal = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set; }
      if (setVal) { setVal.call(el, ${JSON.stringify(text)}); }
      else if ('value' in el) { el.value = ${JSON.stringify(text)}; }
      else if (el.isContentEditable) { el.textContent = ${JSON.stringify(text)}; }
      else { return JSON.stringify({ success: false, error: 'not a text field' }); }
      el.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      return JSON.stringify({ success: true });
    } catch (err) {
      return JSON.stringify({ success: false, error: String(err) });
    }
  })()`
}

/** Type into the focused field, and if real keystrokes could not clear a
 *  masked/hostile input (money, date, number masks that keep re-formatting),
 *  fall back to setting the value directly through the DOM. Returns null on
 *  success or a clear error. */
async function setFocusedField(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  signal?: AbortSignal,
  field?: 'rich' | 'text'
): Promise<{ error?: string; scripted?: boolean; typed: number }> {
  const cleared = await replaceExisting(run, input, text, signal, field)

  // Real keystrokes cleared it and typed fine — no fallback needed.
  if (!cleared.error) {
    return { typed: cleared.typed }
  }

  // Real keystrokes could not empty the field (a mask keeps refilling it).
  // Fall back to a direct DOM value-set, which bypasses the mask.
  const trip = await runJson(run, buildDirectSetScript(text))

  if (trip.kind !== 'answered') {
    return { error: cleared.error, typed: 0 }
  }

  return trip.result.success ? { scripted: true, typed: 0 } : { error: cleared.error, typed: 0 }
}

/** The outcome of one round trip into the page. `silent` is its own case on
 *  purpose: a page that stops answering mid-action is navigating, whereas one
 *  that answers with nothing is broken, and the agent needs to hear the
 *  difference. */
type Trip = { error: string; kind: 'failed' } | { kind: 'answered'; result: PreviewActResult } | { kind: 'silent' }

async function runJson(run: PreviewScriptRunner, code: string, stop?: AbortSignal, limitMs?: number): Promise<Trip> {
  // Pages such as Trendyol replace Promise with ZoneAwarePromise. Electron
  // awaits native promises only, otherwise IPC clones the thenable's state.
  // An async function adopts it into a native promise without changing the page.
  const controller = new AbortController()
  const deadline = Promise.withResolvers<undefined>()
  const left = Math.max(LAST_READ_MS, run.until ? run.until - Date.now() : ACT_TIMEOUT_MS)
  const timer = setTimeout(() => deadline.resolve(undefined), Math.min(left, limitMs ?? left))
  stop?.addEventListener('abort', () => deadline.resolve(undefined), { once: true })
  let raw: unknown

  try {
    raw = await Promise.race([
      run(`(async () => (${code}))()`, controller.signal).catch((error: unknown) => new Error(String(error))),
      deadline.promise
    ])
  } finally {
    clearTimeout(timer)
    // executeJavaScript can stay pending after navigation. Retire its wake
    // lease when this trip ends, not whenever Electron eventually answers.
    controller.abort()
  }

  if (raw === undefined) {
    return { kind: 'silent' }
  }

  if (raw instanceof Error) {
    return { error: 'The page rejected the action: ' + raw.message, kind: 'failed' }
  }

  if (typeof raw !== 'string' || !raw) {
    return { error: 'The page did not answer the action.', kind: 'failed' }
  }

  return { kind: 'answered', result: JSON.parse(raw) as PreviewActResult }
}

interface ReadBack {
  /** The address the action asked for, when it has not opened in time. */
  opening?: string
  /** The page started to load something; `trip` read what was there after. */
  moved: boolean
  trip: Trip
}

/** Run `code`, which reads the page after an action. When the action sent the
 *  page elsewhere, wait for the new page and read that one with `again`: the old
 *  document either dies without answering or answers for a page that is on its
 *  way out. `from` is the document the action was sent to. The wait for a new
 *  page and the read of it share one limit. */
async function readBack(
  run: PreviewScriptRunner,
  documentNow: DocumentNow,
  from: number | undefined,
  code: string,
  // In full: the page may have run `code` already with nobody left to hear it,
  // and would answer a repeat with what changed since then.
  again = buildFinishScript(0, true),
  patienceMs = OPENING_MS
): Promise<ReadBack> {
  const until = Math.min(Date.now() + patienceMs, Math.max(run.until ?? Infinity, Date.now() + LAST_READ_MS))
  let at = from
  let moved = false

  for (;;) {
    if (documentNow()?.generation === at) {
      const left = new AbortController()
      const watch = setInterval(() => documentNow()?.generation !== at && left.abort(), DOCUMENT_POLL_MS)
      const trip = await runJson(run, moved ? again : code, left.signal, moved ? until - Date.now() : undefined)
      clearInterval(watch)

      if (documentNow()?.generation === at) {
        return { moved, opening: moved ? documentNow()?.loading : undefined, trip }
      }
    }

    moved = true

    while (documentNow()?.ready === false && Date.now() < until) {
      await waitMs(DOCUMENT_POLL_MS)
    }

    const now = documentNow()

    if (!now?.ready || Date.now() >= until) {
      return { moved, opening: now?.loading, trip: { kind: 'silent' } }
    }

    at = now.generation
  }
}

/** Run a script that ACTS, once. Null when the page was replaced before the
 *  script answered: the engine acts and answers in one go, so it was still
 *  waiting for its turn. It is never sent again, and the caller must not call it
 *  done. */
async function runOnce(run: PreviewScriptRunner, documentNow: DocumentNow, code: string): Promise<null | Trip> {
  const from = documentNow()?.generation
  const replaced = () => documentNow()?.generation !== from
  const gone = new AbortController()
  let seen = 0
  // One more look first: an answer can be on its way while the page goes.
  const watch = setInterval(() => replaced() && ++seen > 4 && gone.abort(), DOCUMENT_POLL_MS)
  const trip = await runJson(run, code, gone.signal)
  clearInterval(watch)

  return trip.kind !== 'answered' && replaced() ? null : trip
}

/** Say that an action was not done because its page is gone, with everything on
 *  the page that took its place. */
async function pageChanged(run: PreviewScriptRunner, documentNow: DocumentNow): Promise<PreviewActResult> {
  const list = buildFinishScript(0, true)
  const { opening, trip } = await readBack(run, documentNow, documentNow()?.generation, list, list)

  if (trip.kind !== 'answered') {
    return {
      error: `${CHANGED}. ${opening ? `${opening} is still loading` : 'The new page is still loading'}; call elements to see it, then repeat the action if it is still needed.`,
      success: false
    }
  }

  const { elements, title, url } = trip.result

  return {
    elements,
    error: `${CHANGED}. The page is now ${url}, and the list is from there. Repeat the action if it is still needed.`,
    success: false,
    title,
    url
  }
}

/** What to say when nothing could be read back. */
function unreadNote(after: ReadBack): string {
  return after.opening
    ? `This was done and asked for ${after.opening}, which is still loading. Do not repeat it; call elements to see where you are.`
    : NAVIGATED
}

/** A single character is text. Named keys (Enter, Escape, ArrowDown) are not. */
function isPrintableKey(key: string): boolean {
  return key.length === 1
}

/** body/html, or a tag we never learned — a printable key there is a page
 *  shortcut, not text entry. */
function isPageRoot(tag: string | undefined): boolean {
  const normalized = (tag || '').toUpperCase()

  return !normalized || normalized === 'BODY' || normalized === 'HTML'
}

/** The kind of field that holds more than one line, or undefined for one that
 *  does not: there a line break could submit the form. */
function lineField(tag: string | undefined): 'rich' | 'text' | undefined {
  return tag === 'TEXTAREA' ? 'text' : tag && tag !== 'INPUT' ? 'rich' : undefined
}

const stopReason = (signal: AbortSignal) => (signal.reason === 'timeout' ? 'timed out' : 'was interrupted')

/** The loop stopped because the tool timed out or the turn was interrupted.
 *  Say how much landed so the agent does not assume the whole string did. */
function stoppedType(signal: AbortSignal, typed: number, total: number): PreviewActResult {
  return {
    error: `Typing stopped after ${typed} of ${total} characters because the action ${stopReason(signal)}.`,
    success: false
  }
}

/** Past tense of the verb the agent asked for, against what it actually hit. */
function describeDone(action: PreviewActAction, target: string): string {
  if (action.kind === 'type') {
    if (!(action.text ?? '')) {
      return 'cleared ' + target
    }

    return 'typed into ' + target + (action.submit ? ' and submitted' : '')
  }

  if (action.kind === 'press') {
    return 'pressed ' + (action.key || '') + ' on ' + target
  }

  if (action.kind === 'hover') {
    return 'hovered over ' + target
  }

  return 'clicked ' + target
}

/** What has focus instead of the located field, or null when the field has it. */
async function focusedElsewhere(run: PreviewScriptRunner): Promise<null | string> {
  const probe = await runJson(run, buildFocusProbeScript())

  if (probe.kind !== 'answered') {
    return 'the page'
  }

  const { focused, tag } = probe.result as { focused?: boolean; tag?: string }

  return focused === true ? null : String(tag || 'the page')
}

type CellFocus = {
  cellFocused: boolean
  editorOpen: boolean
  focused: boolean
  formOwned: boolean
  gridEditor: boolean
  permanent: boolean
  tag: string
}

async function readCellFocus(run: PreviewScriptRunner): Promise<CellFocus> {
  const probe = await runJson(run, buildCellFocusScript())

  if (probe.kind !== 'answered') {
    return {
      cellFocused: false,
      editorOpen: false,
      focused: false,
      formOwned: false,
      gridEditor: false,
      permanent: false,
      tag: 'the page'
    }
  }

  const result = probe.result as {
    cellFocused?: boolean
    editorOpen?: boolean
    focused?: boolean
    formOwned?: boolean
    gridEditor?: boolean
    permanent?: boolean
    tag?: string
  }

  return {
    cellFocused: result.cellFocused === true,
    editorOpen: result.editorOpen === true,
    focused: result.focused === true,
    formOwned: result.formOwned === true,
    gridEditor: result.gridEditor === true,
    permanent: result.permanent === true,
    tag: String(result.tag || 'the page')
  }
}

const cellOwnsFocus = (focus: CellFocus) => focus.editorOpen || focus.cellFocused || focus.focused

/** Open a grid cell for editing. Select-all is allowed only after this returns
 *  with an open editor. A focused cell alone gets F2, then double-click, then
 *  the single-cell Delete or type-over fallback. Focus is re-checked before
 *  every key. */
async function activateCell(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  signal?: AbortSignal
): Promise<{ aborted?: boolean; error?: string; skipFieldEdit?: boolean; typed?: number }> {
  let focus = await readCellFocus(run)

  if (focus.editorOpen) {
    return {}
  }

  if (!cellOwnsFocus(focus)) {
    return { error: `grid cell is not focused (${focus.tag}); nothing typed` }
  }

  if (signal?.aborted) {
    return { aborted: true, typed: 0 }
  }

  await pressKey(input, 'F2')
  focus = await readCellFocus(run)

  if (focus.editorOpen) {
    return {}
  }

  if (!cellOwnsFocus(focus)) {
    return { error: `grid cell is not focused (${focus.tag}); nothing typed` }
  }

  if (signal?.aborted) {
    return { aborted: true, typed: 0 }
  }

  await clickAt(input, 2)
  focus = await readCellFocus(run)

  if (focus.editorOpen) {
    return {}
  }

  if (!cellOwnsFocus(focus)) {
    return { error: `grid cell is not focused (${focus.tag}); nothing typed` }
  }

  if (signal?.aborted) {
    return { aborted: true, typed: 0 }
  }

  // No editor opened. Never select-all here: on a grid that chord can select
  // every cell, and Delete would then clear them.
  if (!text) {
    await pressControlKey(input, 'Delete')

    return { skipFieldEdit: true, typed: 0 }
  }

  return { skipFieldEdit: true, typed: await typeText(input, text, signal) }
}

async function readCellMatch(
  run: PreviewScriptRunner,
  expected: string
): Promise<{ match: boolean; ok: boolean; secret: boolean; value: string }> {
  const trip = await runJson(run, buildCellReadScript(expected))

  if (trip.kind !== 'answered' || !trip.result.success) {
    return { match: false, ok: false, secret: false, value: '' }
  }

  const result = trip.result as { match?: boolean; secret?: boolean; value?: string }

  return {
    match: result.match === true,
    ok: true,
    secret: result.secret === true,
    value: String(result.value || '')
  }
}

async function neighboursChanged(run: PreviewScriptRunner, remember: boolean): Promise<boolean> {
  const trip = await runJson(run, buildCellNeighbourScript(remember))

  return trip.kind === 'answered' && (trip.result as { changed?: boolean }).changed === true
}

/** After a cell edit, the aimed cell must hold the intended value and the
 *  other cells in the same grid must be unchanged. */
async function finishCellEdit(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  submit: boolean
): Promise<{ enterSent: boolean; error: string | null }> {
  const focus = await readCellFocus(run)
  let enterSent = false

  // Enter commits a grid editor. It must not be sent to a permanent control
  // in the cell, and it must not submit a form unless the caller asked.
  if (focus.gridEditor && (!focus.formOwned || submit)) {
    await pressKey(input, 'Enter')
    enterSent = true
  }

  const read = await readCellMatch(run, text)

  if (!read.ok) {
    return { enterSent, error: 'The edit was sent, but the cell could not be read back.' }
  }

  if (!read.match) {
    const seen = read.secret ? 'a secret value' : JSON.stringify(read.value)

    return {
      enterSent,
      error: `The edit was sent, but the cell read back as ${seen} instead of ${JSON.stringify(text)}.`
    }
  }

  if (await neighboursChanged(run, false)) {
    const seen = read.secret ? 'a secret value' : JSON.stringify(read.value)

    return {
      enterSent,
      error: `The edit was sent and the cell read back as ${seen}, but a neighbouring cell changed.`
    }
  }

  return { enterSent, error: null }
}

async function aimTypedTarget(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  cell: boolean,
  signal?: AbortSignal
): Promise<{ error?: PreviewActResult; skipFieldEdit: boolean; typed: number }> {
  if (!cell) {
    const elsewhere = await focusedElsewhere(run)

    if (elsewhere) {
      return {
        error: { error: `target is not focused (${elsewhere}); nothing typed`, success: false },
        skipFieldEdit: false,
        typed: 0
      }
    }

    return { skipFieldEdit: false, typed: 0 }
  }

  await neighboursChanged(run, true)
  const opened = await activateCell(run, input, text, signal)

  if (opened.aborted && signal) {
    return { error: stoppedType(signal, opened.typed ?? 0, text.length), skipFieldEdit: true, typed: opened.typed ?? 0 }
  }

  if (opened.error) {
    return { error: { error: opened.error, success: false }, skipFieldEdit: false, typed: 0 }
  }

  return { skipFieldEdit: opened.skipFieldEdit === true, typed: opened.typed ?? 0 }
}

function buildAimedValueScript(): string {
  return `(function () {
${preamble()}
  var el = holder.aimed;
  if (!el) { return JSON.stringify({ success: false }); }
  var secret = !!(el.closest && el.closest('[data-secret]')) ||
    ((el.getAttribute('type') || '').toLowerCase() === 'password');
  var value = '';
  if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') { value = String(el.value || ''); }
  else { value = el.textContent || ''; }
  return JSON.stringify({
    secret: secret,
    success: true,
    url: docLocation(),
    value: secret ? '' : value
  });
  function docLocation() {
    try { return document.location ? document.location.href : ''; } catch (e) { return ''; }
  }
})()`
}

async function readAimedValue(
  run: PreviewScriptRunner
): Promise<{ ok: false } | { ok: true; secret: boolean; url: string; value: string }> {
  const trip = await runJson(run, buildAimedValueScript())

  if (trip.kind !== 'answered' || !trip.result.success) {
    return { ok: false }
  }

  const result = trip.result as { secret?: boolean; url?: string; value?: string }

  return {
    ok: true,
    secret: result.secret === true,
    url: String(result.url || ''),
    value: String(result.value || '')
  }
}

async function driveUndo(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  takeFocus: (keep: boolean) => Promise<void>
): Promise<PreviewActResult> {
  const last = lastEdits.get(activeEditTab)

  if (!last) {
    return { error: 'Nothing to undo: drive_preview has not edited a field on this page.', success: false }
  }

  const locate = await runJson(
    run,
    buildLocateScript({ kind: 'locate', ref: last.ref, selector: last.selector }, false)
  )

  if (locate.kind !== 'answered' || !locate.result.success) {
    lastEdits.delete(activeEditTab)

    return {
      error: 'The edited element is gone, so nothing was undone. The page may have navigated or re-rendered it away.',
      success: false
    }
  }

  const current = await readAimedValue(run)

  if (!current.ok || current.url !== last.url) {
    lastEdits.delete(activeEditTab)

    return { error: 'The page navigated after the last edit, so nothing was undone.', success: false }
  }

  if (last.secret || current.secret) {
    return {
      error: 'Undo is not available for a secret field, because its value is not recorded. Nothing was sent.',
      success: false
    }
  }

  if (current.value !== last.after) {
    return {
      error: 'The field changed after the last edit, so undo was not sent. That would remove a later change.',
      success: false
    }
  }

  if (!locate.result.point) {
    return { error: 'Could not work out where the edited element is on screen.', success: false }
  }

  await glideTo(input, locate.result.point)
  await takeFocus(false)
  await clickAt(input)

  const focusError = await undoFocusError(run, input, last.cell)

  if (focusError) {
    return { error: focusError, success: false }
  }

  if (last.scripted) {
    return {
      error:
        'The last edit was written by script because real keys could not clear the field, so undo may not restore it. Nothing was sent.',
      success: false
    }
  }

  return restoreWithUndo(run, input, last)
}

async function undoFocusError(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  cell: boolean
): Promise<string | null> {
  if (cell) {
    return focusCellForUndo(run, input)
  }

  const elsewhere = await focusedElsewhere(run)

  return elsewhere ? `target is not focused (${elsewhere}); nothing undone` : null
}

/** Focus the edited cell for undo without the Delete fallback, which would
 *  change the cell before the undo chord is sent. */
async function focusCellForUndo(run: PreviewScriptRunner, input: PreviewInputHandle): Promise<string | null> {
  let focus = await readCellFocus(run)

  if (focus.editorOpen || cellOwnsFocus(focus)) {
    if (focus.editorOpen) {
      return null
    }

    await pressKey(input, 'F2')
    focus = await readCellFocus(run)

    if (focus.editorOpen || cellOwnsFocus(focus)) {
      return null
    }
  }

  return `grid cell is not focused (${focus.tag}); nothing undone`
}

function undoStep(value: string, last: LastEdit): 'done' | 'partial' | 'unexpected' {
  if (value === last.previous) {
    return 'done'
  }

  // A prefix of the value we left, or of the value we are restoring, is this
  // edit coming apart one step at a time. Anything else is an older edit or
  // someone else's change, and another undo would go past our own.
  if (last.after.startsWith(value) || last.previous.startsWith(value)) {
    return 'partial'
  }

  return 'unexpected'
}

async function restoreWithUndo(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  last: LastEdit
): Promise<PreviewActResult> {
  let undos = 0
  let latest = await readAimedValue(run)

  while (undos < UNDO_LIMIT) {
    const before = latest.ok ? latest.value : ''

    await undoChord(input)
    undos += 1
    latest = await readAimedValue(run)

    if (!latest.ok) {
      return { error: 'Undo was sent, but the field could not be read back.', success: false }
    }

    const step = undoStep(latest.value, last)

    if (step === 'done') {
      lastEdits.delete(activeEditTab)

      return {
        acted: 'undid the last edit',
        note:
          undos === 1
            ? 'One undo restored the previous value.'
            : `${undos} undos were needed to restore the previous value.`,
        success: true
      }
    }

    if (step === 'unexpected') {
      return {
        error: 'Undo produced a value that is not part of the last edit, so it stopped before undoing an older change.',
        success: false
      }
    }

    if (latest.value === before) {
      break
    }
  }

  const gridNote = last.cell
    ? ' This grid did not restore the previous cell value; grids only undo when the grid itself supports undo.'
    : ''

  return {
    error: `Undo did not restore the previous value after ${undos} ${undos === 1 ? 'undo' : 'undos'}.` + gridNote,
    success: false
  }
}

async function rememberEdit(
  run: PreviewScriptRunner,
  action: PreviewActAction,
  cell: boolean,
  snapshot: Awaited<ReturnType<typeof readAimedValue>>,
  scripted: boolean
): Promise<void> {
  if (!snapshot.ok) {
    return
  }

  const after = await readAimedValue(run)
  const secret = snapshot.secret || (after.ok && after.secret)

  lastEdits.set(activeEditTab, {
    after: secret || !after.ok ? '' : after.value,
    cell,
    previous: secret ? '' : snapshot.value,
    ref: action.ref,
    scripted,
    secret,
    selector: action.selector,
    url: snapshot.url
  })
}

/** Click into the located field or cell and replace what it holds. Answers
 *  only when the text did not go in. */
async function typeInto(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  action: PreviewActAction,
  found: PreviewActResult,
  takeFocus: (keep: boolean) => Promise<void>,
  halted: () => Promise<null | PreviewActResult>,
  signal?: AbortSignal
): Promise<null | PreviewActResult> {
  const cell = found.cell === true
  // A cell's tag is not its editor's: a newline there is a commit key, not a
  // line break, so cells keep the plain key path.
  const field = cell ? undefined : lineField(found.tag)
  const text = field ? (action.text ?? '').replace(/\r\n?/g, '\n') : (action.text ?? '')

  if (found.typable === false && !cell) {
    return {
      error: `${String(found.acted || 'That').replace(/^looking at /, '')} is not a text field, so typing into it would only select the text under the pointer. Click it if it opens one, then type into that.`,
      success: false
    }
  }

  await takeFocus(!!found.blocked)
  let halt = await halted()

  // A field the pointer cannot reach is typed into only when it has the focus
  // already, as after a click on a cover that hands it on.
  if (!halt && !found.blocked) {
    await clickAt(input)
    halt = await halted()
  }

  if (halt) {
    return halt
  }

  // Record the value before a cell fallback can clear it.
  const snapshot = await readAimedValue(run)

  // The click is what is supposed to move DOM focus. webContents focus is
  // not that — refuse unless the located editable (or, for a grid cell, an
  // editor tied to that cell) now holds it, before select-all or any
  // character. aimTypedTarget makes that check, and opens the cell editor.
  const aimed = await aimTypedTarget(run, input, text, cell, signal)

  if (aimed.error) {
    return aimed.error
  }

  const skipFieldEdit = aimed.skipFieldEdit
  const typedIntoCell = aimed.typed

  if (signal?.aborted) {
    return stoppedType(signal, typedIntoCell, text.length)
  }

  // Select-and-replace the field's existing value. This is the one spot that
  // survives a controlled React input re-rendering on focus/click: settle
  // first, verify the select actually cleared the field, and if the page
  // threw the selection away we empty it with End+Backspace instead of
  // typing over — never append to stale content. If real keystrokes cannot
  // clear a masked field at all (money/date/number masks keep refilling it),
  // fall back to setting the value directly through the DOM.
  const outcome = skipFieldEdit ? { typed: typedIntoCell } : await setFocusedField(run, input, text, signal, field)

  if (outcome.error) {
    return { error: outcome.error, success: false }
  }

  if (signal?.aborted) {
    return stoppedType(signal, outcome.typed, text.length)
  }

  let enterSent = false

  if (cell) {
    const finished = await finishCellEdit(run, input, text, action.submit === true)

    if (finished.error) {
      return { error: finished.error, success: false }
    }

    enterSent = finished.enterSent
  }

  await rememberEdit(run, action, cell, snapshot, outcome.scripted === true)

  if (action.submit && !enterSent) {
    await pressKey(input, 'Enter')
  }

  return null
}

/** Press a key on the located target, which has the focus. Answers only when the
 *  key was not sent. */
async function pressOn(
  input: PreviewInputHandle,
  action: PreviewActAction,
  found: PreviewActResult,
  takeFocus: (keep: boolean) => Promise<void>,
  halted: () => Promise<null | PreviewActResult>
): Promise<null | PreviewActResult> {
  const key = action.key || 'Enter'

  if (isPrintableKey(key) && action.allowShortcut !== true && isPageRoot(found.tag)) {
    return {
      error: `Refused to press a printable key on ${found.tag || 'body'}. That would be a page shortcut; pass allowShortcut to opt in.`,
      success: false
    }
  }

  await takeFocus(true)
  const halt = await halted()

  if (!halt) {
    await pressKey(input, key)
  }

  return halt
}

/** Look at the target, walk the pointer over, and act on it for real. */
async function driveAction(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  action: PreviewActAction,
  takeFocus: (keep: boolean) => Promise<void>,
  documentNow: DocumentNow,
  signal?: AbortSignal
): Promise<PreviewActResult> {
  // A key press must not be preceded by a click — that would activate the
  // control rather than type into it — so the page hands it focus instead.
  const trip = await runJson(run, buildLocateScript(action, action.kind === 'press'))

  if (trip.kind === 'failed') {
    return { error: trip.error, success: false }
  }

  // Silence after the pointer has been sent can be a navigation tearing the
  // document down. Silence here is earlier: locate never returned, so no
  // input was sent.
  if (trip.kind === 'silent') {
    return { error: UNANSWERED, success: false }
  }

  const found = trip.result

  if (!found.success) {
    return found
  }

  if (!found.point) {
    return { error: 'Could not work out where that element is on screen.', success: false }
  }

  const target = String(found.acted || '').replace(/^looking at /, '')
  const picksOption = action.kind === 'type' && found.tag === 'SELECT'

  // Neither a key press nor choosing an option goes through the pointer, nor
  // does typing into a field that has the focus.
  const pointed = action.kind !== 'press' && !picksOption
  const covered = !!found.blocked && pointed

  const from = documentNow()?.generation

  /** Why no input may be sent any more, asked after every wait before the first
   *  one: the action was stopped, or the target went with its page. */
  const halted = async (): Promise<null | PreviewActResult> => {
    if (signal?.aborted) {
      return action.kind === 'type'
        ? stoppedType(signal, 0, (action.text ?? '').length)
        : { error: `Nothing was ${UNDONE.get(action.kind)} because the action ${stopReason(signal)}.`, success: false }
    }

    return documentNow()?.generation === from ? null : pageChanged(run, documentNow)
  }

  if (covered && (action.kind !== 'type' || (await focusedElsewhere(run)))) {
    return { error: `${target} ${found.blocked}, so nothing was ${UNDONE.get(action.kind)}.`, success: false }
  }

  if (!covered) {
    await glideTo(input, found.point)
  }

  const halt = await halted()

  if (halt) {
    return halt
  }

  // Keys and clicks cannot reach a native dropdown's menu, so the engine picks
  // the option itself.
  if (picksOption) {
    return runScripted(run, action, documentNow)
  }

  if (action.kind === 'click') {
    await clickAt(input)
  } else if (action.kind === 'type') {
    const refused = await typeInto(run, input, action, found, takeFocus, halted, signal)

    if (refused) {
      return refused
    }
  } else if (action.kind === 'press') {
    const refused = await pressOn(input, action, found, takeFocus, halted)

    if (refused) {
      return refused
    }
  }
  // hover is the glide and nothing else — the pointer is already sitting on the
  // target, which is the whole request.

  const after = await readBack(run, documentNow, from, buildFinishScript(SETTLE_MS))

  return reportDone(action, found, after, pointed && !covered)
}

/** The answer for input that was sent. `pointed`: with the pointer, which the page
 *  must have seen. */
function reportDone(
  action: PreviewActAction,
  found: PreviewActResult,
  after: ReadBack,
  pointed: boolean
): PreviewActResult {
  const acted = describeDone(action, String(found.acted || '').replace(/^looking at /, ''))

  // The action itself already happened as real input, so a page that will not
  // answer the read-back is a page that navigated — never a failed click.
  if (after.trip.kind !== 'answered') {
    return { acted, note: unreadNote(after), success: true }
  }

  const { hit, navigated, ...result } = after.trip.result as PreviewActResult & {
    hit?: { tag: string; trusted: boolean } | null
    navigated?: boolean
  }

  // A download starts like a navigation and leaves the page, and the witness, in
  // place. A page brought back from history has an old witness and a new address.
  const moved = navigated === true || (after.moved && found.url !== result.url)

  // The witness the locate trip armed. No record means the input never reached
  // the document, unless that document is gone and the witness with it.
  if (!hit && !moved && pointed && CLICKS.indexOf(action.kind) !== -1) {
    return {
      ...result,
      error: 'The pointer input never reached the page, so nothing was ' + acted.split(' ')[0] + '.',
      success: false
    }
  }

  return {
    ...result,
    acted,
    note: wentNote(moved, found.url, result.url) ?? hitNote(hit) ?? menuNote(action, found),
    success: true
  }
}

/** Name the page an action led to. Many sites change the address and the content
 *  without loading a new document, so the address alone counts too. */
function wentNote(moved: boolean, from?: string, to?: string): string | undefined {
  if (moved) {
    return `The page navigated to ${to}. The inventory is from there.`
  }

  return from && to && from !== to ? `The page address is now ${to}.` : undefined
}

/** Say where the menu went, since the re-read after the click shows no change. */
function menuNote(action: PreviewActAction, found: PreviewActResult): string | undefined {
  return action.kind === 'click' && found.tag === 'SELECT' ? DROPDOWN_MENU : undefined
}

/** Flag a click the overlay intercepted, which would otherwise look like a page
 *  that simply ignored it. */
function hitNote(hit?: { tag: string; trusted: boolean } | null): string | undefined {
  return hit && hit.tag === 'HERMES-WATCH' ? 'The action overlay intercepted the click instead of the page.' : undefined
}

/** How far a screenful is, whether there is anywhere to go, and a spot to wheel
 *  over — the renderer cannot see the guest viewport to work any of it out. */
function buildScrollAnchorScript(): string {
  return `(function () {
${preamble()}
  var sc = document.scrollingElement || document.documentElement;
  var track = sc.clientHeight || window.innerHeight;
  return Promise.resolve(JSON.stringify({
    page: Math.round(window.innerHeight * 0.9),
    point: { x: Math.round(window.innerWidth / 2), y: Math.round(track / 2) },
    span: sc.scrollHeight - track,
    success: true
  }));
})()`
}

/** Scroll the page the way a hand does — wheel it. The scripted path calls
 *  `scrollBy`, which moves the page without the page ever seeing an input
 *  event, so scroll-linked headers, reveal animations and infinite-scroll
 *  loaders all stay asleep through a scroll that looked like it happened. */
async function driveScroll(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  action: PreviewActAction,
  documentNow: DocumentNow
): Promise<PreviewActResult> {
  const far = action.amount ?? 0

  const trip = await runOnce(run, documentNow, buildScrollAnchorScript())

  if (!trip) {
    return pageChanged(run, documentNow)
  }

  if (trip.kind === 'failed') {
    return { error: trip.error, success: false }
  }

  if (trip.kind === 'silent') {
    return { error: UNANSWERED, success: false }
  }

  const from = documentNow()?.generation
  const anchor = trip.result as PreviewActResult & { page?: number; span?: number }

  if (!anchor.span) {
    return { ...anchor, acted: 'scrolled the page', note: 'The page has nothing to scroll — it all fits already.' }
  }

  // A person does not move the mouse to scroll; the wheel turns wherever their
  // hand already is. Only send it somewhere if it has never been anywhere.
  if (!pointerPlaced(input) && anchor.point) {
    await glideTo(input, anchor.point)
  }

  await wheelBy(input, action.amount ?? anchor.page ?? 600)

  // The wheel turned over a page that is gone, or going.
  if (documentNow()?.generation !== from) {
    return pageChanged(run, documentNow)
  }

  const after = await runJson(run, buildFinishScript(SETTLE_MS))

  if (after.kind !== 'answered') {
    return { acted: 'scrolled the page', note: NAVIGATED, success: true }
  }

  return { ...after.result, acted: 'scrolled the page', success: true }
}

/** Run one action against the page of the ACTIVE tab among those `owner`
 *  (the requesting session's stored id; omitted = the focused session) may
 *  see. `kind` is a bare string: the verb arrives off the wire, and the
 *  history ones never reach the in-page engine. `mayStart` is asked once the
 *  page is awake, since the chat can be closed while it wakes. */
export async function actOnActivePreview(
  action: Omit<PreviewActAction, 'kind'> & { kind: string },
  signal?: AbortSignal,
  owner?: PreviewOwner,
  mayStart: () => boolean = () => true
): Promise<PreviewActResult> {
  const nav = NAV_ACTIONS.find(verb => verb === action.kind)

  if (nav) {
    const handle = activePreviewNav(owner)

    if (!handle) {
      return { error: nothingToDrive(owner), success: false }
    }

    const pageId = activePreviewTabFor(owner)?.id
    const before = pageId ? previewDocumentOf(pageId)?.generation : undefined

    if (pageId) {
      takeHeldByPage(pageId)
    }

    handle[nav]()
    lastEdits.delete(activePreviewTabFor(owner)?.id || '')

    if (pageId && before !== undefined && (await heldByPage(pageId, before))) {
      return { error: PAGE_STAYED, success: false }
    }

    // Navigation is fire-and-forget through the webview; the new document has
    // its own refs, so the agent has to re-inventory either way.
    return { acted: nav, note: 'Page is loading — call elements to see what is on it.', success: true }
  }

  const runner = activePreviewScriptRunner(owner)

  if (!runner) {
    return { error: nothingToDrive(owner), success: false }
  }

  const tabId = activePreviewTabFor(owner)?.id
  activeEditTab = tabId || ''
  const documentNow = () => (tabId ? previewDocumentOf(tabId) : null)
  const mayAct = tabId ? previewAccess(owner, tabId) : () => true

  // Asked before every script and input event: the page was looked up once, and
  // the user can switch chats or unpin it while the action is still running.
  const requireAccess = () => {
    if (!mayAct()) {
      throw new Error(NO_LONGER_SHARED)
    }
  }

  const run: PreviewScriptRunner = (code, tripSignal) => {
    requireAccess()

    return runner(code, signal && tripSignal ? AbortSignal.any([signal, tripSignal]) : (signal ?? tripSignal))
  }

  run.until = Date.now() + ACT_TIMEOUT_MS

  const page = activePreviewInput(owner)

  const input: PreviewInputHandle | null = page && {
    focus: page.focus,
    page,
    send: event => {
      requireAccess()
      page.send(event)
    }
  }

  // Focusing the page takes the keyboard from the composer. A page pinned into
  // the chat on screen is visible there, so a chat that is not in front must
  // not: the user's next keys would go into the page. Checked at the moment of
  // use, since the user can switch chats mid-action.
  const takeFocus = async (keep: boolean) => {
    if (!isOffscreenRequest(owner) && input?.focus()) {
      await runJson(run, buildFocusArrivalScript(keep))
    }
  }

  const perform = async () => {
    const act = () => actWithChannels(action as PreviewActAction, run, input, takeFocus, documentNow, signal)

    // Looking at the page or marking it cannot send it anywhere.
    if (!tabId || action.kind === 'elements' || ANNOTATION_SCRIPTS.has(action.kind)) {
      return act()
    }

    noteAgentTouch(tabId)
    takeHeldByPage(tabId)
    const result = await act()

    return takeHeldByPage(tabId) ? { ...result, note: PAGE_STAYED } : result
  }

  // The first script's deadline has not started while wake acquisition waits.
  // Bound that wait too, without imposing a deadline on long typing actions.
  const acquisition = new AbortController()
  const timeout = setTimeout(() => acquisition.abort(new Error(UNANSWERED)), ACT_TIMEOUT_MS)
  const activitySignal = signal ? AbortSignal.any([signal, acquisition.signal]) : acquisition.signal

  try {
    if (!runner.withActivity) {
      return await perform()
    }

    return await runner.withActivity<PreviewActResult>(async () => {
      clearTimeout(timeout)

      return mayStart() ? perform() : { error: CHAT_CLOSED, success: false }
    }, activitySignal)
  } catch (error) {
    return { error: error instanceof Error ? error.message : String(error), success: false }
  } finally {
    clearTimeout(timeout)
  }
}

/** Whether the page refuses the navigation just asked of it, rather than starting it. */
async function heldByPage(tabId: string, before: number): Promise<boolean> {
  const until = Date.now() + STAY_ANSWER_MS

  while (Date.now() < until && previewDocumentOf(tabId)?.generation === before) {
    if (takeHeldByPage(tabId)) {
      return true
    }

    await new Promise(resolve => setTimeout(resolve, 20))
  }

  return takeHeldByPage(tabId)
}

async function actWithChannels(
  typed: PreviewActAction,
  run: PreviewScriptRunner,
  input: PreviewInputHandle | null,
  takeFocus: (keep: boolean) => Promise<void>,
  documentNow: DocumentNow,
  signal?: AbortSignal
): Promise<PreviewActResult> {
  // Annotation, not interaction: nothing is clicked, nothing settles, and the
  // page is not re-read, so these skip the whole act-then-inventory path.
  const annotation = ANNOTATION_SCRIPTS.get(typed.kind)

  if (annotation) {
    const trip = await runJson(run, annotation(typed))

    if (trip.kind === 'failed') {
      return { error: trip.error, success: false }
    }

    return trip.kind === 'answered' ? trip.result : { error: UNCONFIRMED, success: false }
  }

  if (typed.kind === 'undo') {
    if (!input) {
      return { error: 'Undo needs a live page that can receive real key input.', success: false }
    }

    return driveUndo(run, input, takeFocus)
  }

  if (input && DRIVEN.indexOf(typed.kind) !== -1) {
    return driveAction(run, input, typed, takeFocus, documentNow, signal)
  }

  // A plain page scroll is a wheel gesture. Jumping to an end is not — no hand
  // wheels to the bottom of a long article — so `to` stays a scripted glide.
  const plain = typed.kind === 'scroll' && !typed.to && !typed.ref && !typed.selector

  if (plain && input) {
    return driveScroll(run, input, typed, documentNow)
  }

  return typed.kind === 'elements' ? lookOver(run, typed, documentNow) : runScripted(run, typed, documentNow)
}

/** List what is on the page. Nothing is done to it, so a page that took its
 *  place meanwhile is simply listed instead. */
async function lookOver(
  run: PreviewScriptRunner,
  typed: PreviewActAction,
  documentNow: DocumentNow
): Promise<PreviewActResult> {
  const look = (full?: boolean) => buildScriptedScript({ ...typed, full })
  const from = documentNow()?.generation
  const { moved, opening, trip } = await readBack(run, documentNow, from, look(typed.full), look(true), ACT_TIMEOUT_MS)

  if (trip.kind === 'failed') {
    return { error: trip.error, success: false }
  }

  if (trip.kind === 'silent') {
    return { error: `${opening || 'The page'} is still loading. Call elements again in a moment.`, success: false }
  }

  return { ...trip.result, note: trip.result.note ?? wentNote(moved, undefined, trip.result.url) }
}

/** Let the engine act by itself, with no real input, and then re-read the page.
 *  Two trips: only the answer to the first one says that the action was done. */
async function runScripted(
  run: PreviewScriptRunner,
  typed: PreviewActAction,
  documentNow: DocumentNow
): Promise<PreviewActResult> {
  const from = documentNow()?.generation
  const did = await runOnce(run, documentNow, buildScriptedScript(typed))

  if (!did) {
    return pageChanged(run, documentNow)
  }

  if (did.kind !== 'answered') {
    return { error: did.kind === 'failed' ? did.error : UNCONFIRMED, success: false }
  }

  if (!did.result.success) {
    return did.result
  }

  const after = await readBack(run, documentNow, from, buildRereadScript(SETTLE_MS))

  if (after.trip.kind !== 'answered') {
    return { ...did.result, note: did.result.note ?? unreadNote(after) }
  }

  // One or the other, never both: a re-read answers with the whole inventory
  // only when it is the first look at this page.
  const { delta, elements, title, url } = after.trip.result

  return {
    ...did.result,
    delta,
    elements,
    note: after.moved ? wentNote(true, undefined, url) : did.result.note,
    title,
    url
  }
}

// Self-accept so an edit here, or to the in-page sources this module
// stringifies, doesn't reload the whole renderer out from under a live session.
// The bridge re-requests this module per action in dev, so it picks the change
// up without one (see loadPreviewEngine in gateway-event/desktop-bridge.ts).
if (import.meta.hot) {
  import.meta.hot.accept()
}
