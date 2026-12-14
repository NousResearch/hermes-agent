import { afterEach, describe, expect, it } from "vitest";

import { $sessionStates } from "@/store/session-states";

import {
  $previewViewports,
  setPreviewViewport,
  settledViewportTabs,
} from "./preview-viewport";
import { viewportFit } from "./preview-viewport-frame";

afterEach(() => {
  $previewViewports.set({});
  $sessionStates.set({});
});

describe("temporary preview viewport", () => {
  it("ends when the turn that set it settles, and only then", () => {
    const lease = {
      height: 844,
      label: "mobile",
      runtimeId: "rt-1",
      width: 390,
    };
    const other = {
      height: 768,
      label: "1024x768",
      runtimeId: "rt-other-window",
      width: 1024,
    };
    const unowned = { height: 900, label: "desktop", width: 1440 };

    expect(
      settledViewportTabs(
        { a: lease, b: other, c: unowned },
        { "rt-1": { busy: true } },
      ),
    ).toEqual([]);
    expect(
      settledViewportTabs(
        { a: lease, b: other, c: unowned },
        { "rt-1": { busy: false } },
      ),
    ).toEqual(["a"]);

    // Wired to the live session store: Stop or a finished reply clears it.
    setPreviewViewport("tab-1", lease);
    $sessionStates.set({ "rt-1": { busy: true } } as never);
    expect($previewViewports.get()["tab-1"]).toEqual(lease);
    $sessionStates.set({ "rt-1": { busy: false } } as never);
    expect($previewViewports.get()["tab-1"]).toBeUndefined();
  });

  it("fits the page into the pane without enlarging it", () => {
    expect(viewportFit({ height: 900, width: 600 }, 390, 844)).toEqual({
      left: 105,
      scale: 1,
    });

    const wide = viewportFit({ height: 700, width: 480 }, 1440, 900);
    expect(wide.scale).toBeCloseTo(1 / 3);
    expect(wide.left).toBe(0);
  });
});
