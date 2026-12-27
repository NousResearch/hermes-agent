// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { pollWhileVisible } from "./visible-poll";

let visibility: { mockReturnValue: (value: DocumentVisibilityState) => unknown };
const show = (value: DocumentVisibilityState) => {
  visibility.mockReturnValue(value);
  document.dispatchEvent(new Event("visibilitychange"));
};

beforeEach(() => {
  vi.useFakeTimers();
  visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("asks nothing while hidden, asks at once when shown, and does not need focus", async () => {
  vi.spyOn(document, "hasFocus").mockReturnValue(false);
  const poll = vi.fn(async () => undefined);
  const stop = pollWhileVisible(5_000, [poll]);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(poll).toHaveBeenCalledTimes(13);

  show("hidden");
  await vi.advanceTimersByTimeAsync(600_000);
  expect(poll).toHaveBeenCalledTimes(13);

  show("visible");
  expect(poll).toHaveBeenCalledTimes(14);

  await vi.advanceTimersByTimeAsync(0);
  stop();
  show("visible");
  await vi.advanceTimersByTimeAsync(60_000);
  expect(poll).toHaveBeenCalledTimes(14);
});

it("reads again after a slow read that was still pending when the tab was shown", async () => {
  let finish!: () => void;
  const shown: boolean[] = [];
  const poll = vi.fn((_: AbortSignal, onShow: boolean) => {
    shown.push(onShow);
    return new Promise<void>((resolve) => { finish = resolve; });
  });
  const stop = pollWhileVisible(5_000, [poll]);
  show("hidden");
  show("visible");
  expect(shown).toEqual([false]);
  finish();
  await vi.advanceTimersByTimeAsync(0);
  expect(shown).toEqual([false, true]);
  stop();
});

it("reads once in a tab opened in the background, so it is filled in when first shown", async () => {
  visibility.mockReturnValue("hidden");
  const poll = vi.fn(async () => undefined);
  const stop = pollWhileVisible(5_000, [poll]);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(poll).toHaveBeenCalledTimes(1);
  stop();
});

it("gives up a read that never ends, drops its late answer, and keeps polling", async () => {
  const signals: AbortSignal[] = [];
  const poll = vi.fn((signal: AbortSignal) => {
    signals.push(signal);
    return signals.length === 1 ? new Promise<void>(() => undefined) : Promise.resolve();
  });
  const stop = pollWhileVisible(5_000, [poll]);
  show("hidden");
  show("visible");
  await vi.advanceTimersByTimeAsync(59_000);
  expect(poll).toHaveBeenCalledTimes(1);
  await vi.advanceTimersByTimeAsync(11_000);
  expect(signals[0]!.aborted).toBe(true);
  expect(poll.mock.calls.length).toBeGreaterThan(2);
  stop();
});
