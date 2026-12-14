/**
 * PREVIEW VIEWPORT — the temporary CSS viewport `drive_preview action=viewport`
 * puts a Browser tab at, so a responsive check runs at a known width instead of
 * whatever size the pane happens to be.
 *
 * The page's CSS viewport is the size of the element hosting it, so a lease
 * sizes that host to exactly W×H CSS px and scales it down to fit the pane
 * (`preview-viewport-frame.tsx`). Media queries see W; the device pixel ratio
 * is the monitor's, untouched, and is reported as measured.
 *
 * A lease is temporary by construction: it ends on `size=reset`, on the
 * user's Restore click, or when the turn that set it settles (Stop included),
 * so a check never leaves the user's pane at a phone width.
 */

import { atom } from "nanostores";

import type {
  PreviewActAction,
  PreviewActResult,
} from "@/lib/preview-act/types";
import { ownerIdentity, type PreviewOwner } from "@/store/preview-ownership";
import { $sessionStates } from "@/store/session-states";

import { activePreviewTabFor } from "./preview-active-tab";
import {
  activePreviewScriptRunner,
  type PreviewScriptRunner,
} from "./preview-script-runner";

export interface PreviewViewportLease {
  height: number;
  label: string;
  /** The runtime whose turn set it; its settling restores the pane. Absent
   *  when no turn owns it (a pop-out window's copy), which only reset and the
   *  user's Restore clear. */
  runtimeId?: string;
  width: number;
}

/** Tab id → its temporary viewport. No entry = the pane's own size. */
export const $previewViewports = atom<
  Readonly<Record<string, PreviewViewportLease>>
>({});

export function setPreviewViewport(
  tabId: string,
  lease: PreviewViewportLease,
): void {
  $previewViewports.set({ ...$previewViewports.get(), [tabId]: lease });
}

export function clearPreviewViewport(tabId: string): void {
  const { [tabId]: gone, ...rest } = $previewViewports.get();

  if (gone) {
    $previewViewports.set(rest);
  }
}

/** Leases whose owning turn has settled. A runtime the window has no state
 *  for is not judged: it may be another window's session. */
export function settledViewportTabs(
  leases: Readonly<Record<string, PreviewViewportLease>>,
  states: Readonly<Record<string, { busy: boolean }>>,
): string[] {
  return Object.entries(leases)
    .filter(
      ([, lease]) =>
        lease.runtimeId &&
        states[lease.runtimeId] &&
        !states[lease.runtimeId].busy,
    )
    .map(([tabId]) => tabId);
}

$sessionStates.listen((states) => {
  for (const tabId of settledViewportTabs($previewViewports.get(), states)) {
    clearPreviewViewport(tabId);
  }
});

/** What the page reports at its current size. */
export interface PreviewViewportMeasure {
  /** devicePixelRatio as the page sees it (the monitor's; not emulated). */
  dpr: number;
  height: number;
  /** Outermost elements reaching past the right edge, document order. */
  offenders: { right: number; what: string }[];
  /** CSS px the document is wider than its viewport; 0 = no horizontal scroll. */
  overflowX: number;
  width: number;
}

/** Runs in the guest page. Self-contained: stringified, so no closures. */
export function measureViewportInPage(): string {
  const doc = document.documentElement;
  const limit = doc.clientWidth + 1;
  const clipped = (el: Element) => {
    for (
      let node = el.parentElement;
      node && node !== document.body && node !== doc;
      node = node.parentElement
    ) {
      if (getComputedStyle(node).overflowX !== "visible") {
        return true;
      }
    }

    return false;
  };
  const wide: Element[] = [];
  const nodes = document.body ? document.body.querySelectorAll("*") : [];
  const scan = Math.min(nodes.length, 6000);

  for (let i = 0; i < scan && wide.length < 40; i++) {
    const el = nodes[i];
    const box = el.getBoundingClientRect();

    if (
      box.width &&
      box.height &&
      box.right + window.scrollX > limit &&
      !wide.some((o) => o.contains(el)) &&
      !clipped(el)
    ) {
      wide.push(el);
    }
  }

  const describe = (el: Element) => {
    const id = el.id ? `#${el.id}` : "";
    const cls =
      !id && typeof el.className === "string" && el.className.trim()
        ? `.${el.className.trim().split(/\s+/)[0]}`
        : "";
    const text = (el.textContent || "")
      .trim()
      .replace(/\s+/g, " ")
      .slice(0, 40);

    return `${el.tagName.toLowerCase()}${id}${cls}${text ? ` "${text}"` : ""}`;
  };

  return JSON.stringify({
    dpr: window.devicePixelRatio,
    height: window.innerHeight,
    offenders: wide
      .slice(0, 5)
      .map((el) => ({
        right: Math.round(el.getBoundingClientRect().right + window.scrollX),
        what: describe(el),
      })),
    overflowX: Math.max(0, doc.scrollWidth - doc.clientWidth),
    width: window.innerWidth,
  });
}

const MEASURE_SCRIPT = `(${measureViewportInPage.toString()})()`;
const APPLY_DEADLINE_MS = 2_000;
const POLL_MS = 100;
const NOTHING_OPEN =
  "No live page is open in the in-app browser — open one with open_preview first.";

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function measure(
  run: PreviewScriptRunner,
): Promise<null | PreviewViewportMeasure> {
  try {
    const raw = await run(
      MEASURE_SCRIPT,
      AbortSignal.timeout(APPLY_DEADLINE_MS),
    );

    return typeof raw === "string"
      ? (JSON.parse(raw) as PreviewViewportMeasure)
      : null;
  } catch {
    return null;
  }
}

/** Measure once the page has laid out at `width` (null = whatever it settles at). */
async function measureSettled(
  run: PreviewScriptRunner,
  width: null | number,
): Promise<null | PreviewViewportMeasure> {
  const deadline = Date.now() + APPLY_DEADLINE_MS;
  let last: null | PreviewViewportMeasure = null;

  do {
    await wait(POLL_MS);
    last = await measure(run);
  } while (
    (!last || (width !== null && last.width !== width)) &&
    Date.now() < deadline
  );

  return last;
}

function overflowNote(seen: PreviewViewportMeasure): string {
  if (!seen.overflowX) {
    return "No horizontal overflow.";
  }

  const who = seen.offenders
    .map((o) => `${o.what} (right edge ${o.right}px)`)
    .join("; ");

  return `Horizontal overflow: the page is ${seen.overflowX}px wider than the viewport${who ? ` — ${who}` : ""}.`;
}

/** drive_preview action=viewport: set (or reset) the active tab's viewport and
 *  answer with what the page then measures. */
export async function actOnPreviewViewport(
  action: PreviewActAction,
  owner?: PreviewOwner,
): Promise<PreviewActResult> {
  const tab = activePreviewTabFor(owner);
  const run = activePreviewScriptRunner(owner);

  if (!tab || !run) {
    return { error: NOTHING_OPEN, success: false };
  }

  if (action.reset) {
    const had = Boolean($previewViewports.get()[tab.id]);
    clearPreviewViewport(tab.id);
    const seen = await measureSettled(run, null);

    return {
      acted: had
        ? "restored the pane size"
        : "the pane was already at its own size",
      success: true,
      viewport: seen ?? undefined,
    };
  }

  const { height, width } = action;

  if (!width || !height) {
    return {
      error: "viewport needs a width and height, or reset.",
      success: false,
    };
  }

  const runtimeId = ownerIdentity(owner ?? null).runtimeId ?? undefined;
  setPreviewViewport(tab.id, {
    height,
    label: action.label || `${width}x${height}`,
    runtimeId,
    width,
  });
  const seen = await measureSettled(run, width);

  if (!seen) {
    return {
      acted: `viewport ${width}x${height}`,
      note: "The page did not answer a measurement.",
      success: true,
    };
  }

  const applied = seen.width === width && seen.height === height;
  const note = applied
    ? overflowNote(seen)
    : `The page measures ${seen.width}x${seen.height}, not the ${width}x${height} asked for. ${overflowNote(seen)}`;

  return {
    acted: `viewport ${width}x${height}`,
    note: `${note} Temporary: restored at the end of this turn, or with size=reset.`,
    success: true,
    viewport: seen,
  };
}
