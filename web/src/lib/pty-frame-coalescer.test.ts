import { describe, expect, it, vi } from "vitest";

import {
  createChatPtyCoalescer,
  createPtyFlushSink,
  PtyFrameCoalescer,
} from "./pty-frame-coalescer";

// Manual frame scheduler: scheduled callbacks queue up until the test
// pumps a frame, mirroring requestAnimationFrame batching.
function makeScheduler() {
  const pending = new Map<number, () => void>();
  let nextId = 1;
  return {
    scheduledCount: 0,
    schedule(cb: () => void): number {
      this.scheduledCount++;
      const id = nextId++;
      pending.set(id, cb);
      return id;
    },
    cancel(id: number): void {
      pending.delete(id);
    },
    pump(): void {
      const callbacks = [...pending.values()];
      pending.clear();
      for (const cb of callbacks) cb();
    },
    get pendingCount(): number {
      return pending.size;
    },
  };
}

function makeCoalescer(opts?: {
  active?: () => boolean;
  maxBufferedChars?: number;
}) {
  const write = vi.fn();
  const scheduler = makeScheduler();
  let active = true;
  const coalescer = new PtyFrameCoalescer({
    write,
    isActive: opts?.active ?? (() => active),
    schedule: (cb) => scheduler.schedule(cb),
    cancel: (id) => scheduler.cancel(id),
    maxBufferedChars: opts?.maxBufferedChars,
  });
  return {
    coalescer,
    write,
    scheduler,
    setActive(value: boolean) {
      active = value;
    },
  };
}

describe("PtyFrameCoalescer", () => {
  it("coalesces a burst of frames into one ordered write per frame pump", () => {
    const { coalescer, write, scheduler } = makeCoalescer();
    coalescer.push("hello ");
    coalescer.push("world");
    expect(write).not.toHaveBeenCalled();

    scheduler.pump();

    expect(write).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledWith("hello world");
  });

  it("schedules only once per burst and re-schedules after flushing", () => {
    const { coalescer, write, scheduler } = makeCoalescer();
    coalescer.push("a");
    coalescer.push("b");
    coalescer.push("c");
    expect(scheduler.scheduledCount).toBe(1);

    scheduler.pump();
    coalescer.push("d");
    expect(scheduler.scheduledCount).toBe(2);

    scheduler.pump();
    expect(write.mock.calls).toEqual([["abc"], ["d"]]);
  });

  it("buffers without writing or scheduling while inactive, then flushes on requestFlush after reactivation", () => {
    const { coalescer, write, scheduler, setActive } = makeCoalescer();
    setActive(false);

    coalescer.push("hidden-1 ");
    coalescer.push("hidden-2");
    expect(scheduler.scheduledCount).toBe(0);

    coalescer.requestFlush();
    scheduler.pump();
    expect(write).not.toHaveBeenCalled();

    setActive(true);
    coalescer.requestFlush();
    scheduler.pump();
    expect(write).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledWith("hidden-1 hidden-2");
  });

  it("caps the inactive buffer to the newest tail, dropping oldest chunks", () => {
    const { coalescer, write, scheduler, setActive } = makeCoalescer({
      maxBufferedChars: 10,
    });
    setActive(false);

    coalescer.push("12345");
    coalescer.push("67890");
    coalescer.push("abcde");
    expect(coalescer.bufferedChars).toBe(10);

    setActive(true);
    coalescer.flushNow();
    expect(write).toHaveBeenCalledWith("67890abcde");
    expect(scheduler.pendingCount).toBe(0);
  });

  it("keeps only the tail when a single chunk exceeds the cap", () => {
    const { coalescer, write } = makeCoalescer({ maxBufferedChars: 10 });
    coalescer.push("0123456789ABCDEF");
    expect(coalescer.bufferedChars).toBe(10);

    coalescer.flushNow();
    expect(write).toHaveBeenCalledWith("6789ABCDEF");
  });

  it("flushNow writes immediately, cancels the scheduled flush, and is a no-op when empty", () => {
    const { coalescer, write, scheduler } = makeCoalescer();
    coalescer.flushNow();
    expect(write).not.toHaveBeenCalled();

    coalescer.push("now");
    coalescer.flushNow();
    expect(write).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledWith("now");
    expect(scheduler.pendingCount).toBe(0);

    scheduler.pump();
    expect(write).toHaveBeenCalledTimes(1);
    expect(coalescer.bufferedChars).toBe(0);
  });

  it("ignores empty pushes without scheduling", () => {
    const { coalescer, write, scheduler } = makeCoalescer();
    coalescer.push("");
    expect(scheduler.scheduledCount).toBe(0);
    scheduler.pump();
    expect(write).not.toHaveBeenCalled();
  });

  it("createPtyFlushSink drops the WebGL addon for shaping-requiring text, then writes with follow-scroll and reports the written text", () => {
    const dispose = vi.fn();
    const clearWebglAddon = vi.fn();
    const write = vi.fn();
    const onWritten = vi.fn();
    const sink = createPtyFlushSink({
      write,
      scrollToBottom: vi.fn(),
      shouldFollowScroll: () => true,
      onWritten,
      getWebglAddon: () => ({ dispose }),
      clearWebglAddon,
      needsDomShaping: (text) => text.includes("complex"),
    });

    sink("complex payload");

    expect(dispose).toHaveBeenCalledTimes(1);
    expect(clearWebglAddon).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledTimes(1);
    expect(write.mock.calls[0]?.[0]).toBe("complex payload");
    expect(typeof write.mock.calls[0]?.[1]).toBe("function");
    expect(onWritten).toHaveBeenCalledWith("complex payload");
  });

  it("createPtyFlushSink keeps the WebGL addon and omits follow-scroll when neither applies", () => {
    const dispose = vi.fn();
    const write = vi.fn();
    const sink = createPtyFlushSink({
      write,
      scrollToBottom: vi.fn(),
      shouldFollowScroll: () => false,
      getWebglAddon: () => ({ dispose }),
      clearWebglAddon: vi.fn(),
      needsDomShaping: () => false,
    });

    sink("plain payload");

    expect(dispose).not.toHaveBeenCalled();
    expect(write.mock.calls[0]?.[1]).toBeUndefined();
  });

  it("createChatPtyCoalescer registers itself in the ref and writes pushed frames through the sink", () => {
    const scheduler = makeScheduler();
    const ref: { current: PtyFrameCoalescer | null } = { current: null };
    const write = vi.fn();
    const coalescer = createChatPtyCoalescer({
      ref,
      isActive: () => true,
      schedule: (cb) => scheduler.schedule(cb),
      cancel: (id) => scheduler.cancel(id),
      write,
      scrollToBottom: vi.fn(),
      shouldFollowScroll: () => false,
      getWebglAddon: () => null,
      clearWebglAddon: vi.fn(),
      needsDomShaping: () => false,
    });

    expect(ref.current).toBe(coalescer);
    coalescer.push("ab");
    coalescer.push("cd");
    scheduler.pump();
    expect(write).toHaveBeenCalledWith("abcd", undefined);
  });

  it("dispose cancels the scheduled flush, drops buffered text, and ignores later pushes", () => {
    const { coalescer, write, scheduler } = makeCoalescer();
    coalescer.push("gone");
    coalescer.dispose();

    expect(scheduler.pendingCount).toBe(0);
    scheduler.pump();
    expect(write).not.toHaveBeenCalled();
    expect(coalescer.bufferedChars).toBe(0);

    coalescer.push("late");
    scheduler.pump();
    expect(write).not.toHaveBeenCalled();
  });
});
