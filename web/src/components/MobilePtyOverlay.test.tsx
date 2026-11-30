// @vitest-environment jsdom
import { act, createRef, type RefObject } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { diff, MobilePtyOverlay } from "./MobilePtyOverlay";

// jsdom does not implement ResizeObserver; the overlay uses it to
// re-measure after font load / orientation. A no-op is enough.
beforeAll(() => {
  if (typeof globalThis.ResizeObserver === "undefined") {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  }
});

const i18nMock = vi.hoisted(() => ({
  useI18n: () => ({
    t: {
      chatPage: {
        mobileOverlay: {
          placeholder: "test placeholder",
          ariaLabel: "test aria",
        },
      },
    },
  }),
}));
vi.mock("@/i18n", () => i18nMock);

const DEL = "\x7f";

describe("diff", () => {
  it("returns empty when nothing changed", () => {
    expect(diff("hello", "hello")).toBe("");
  });

  it("returns the appended suffix on plain append", () => {
    expect(diff("hel", "hello")).toBe("lo");
  });

  it("returns N DELs on tail trim", () => {
    expect(diff("hello", "hel")).toBe(DEL + DEL);
  });

  it("emits DEL + inserted tail on mid-string replace", () => {
    expect(diff("teh", "the")).toBe(DEL + DEL + "he");
  });

  it("counts backspaces in UTF-16 units so an emoji sends two DELs", () => {
    // U+1F600 is one codepoint but two UTF-16 units; the Ink prompt's
    // slice(0,-1) removes one unit per DEL, so a single DEL would
    // leave a lone surrogate on the server.
    const withEmoji = "a😀";
    expect(diff(withEmoji, "a")).toBe(DEL + DEL);
  });

  it("never splits a surrogate pair at the common-suffix boundary", () => {
    // Replace mid-string while keeping a trailing emoji; the tail
    // match must step back one unit to keep the pair atomic.
    const prev = "a😀";
    const next = "b😀";
    const out = diff(prev, next);
    // Whatever was sent, the ordering must leave the emoji intact.
    expect(out.endsWith("😀") || out === DEL + "b").toBe(true);
  });
});

describe("<MobilePtyOverlay>", () => {
  let container: HTMLDivElement;
  let root: Root;
  let sendRef: RefObject<((data: string) => void) | null>;
  let hostRef: RefObject<HTMLDivElement | null>;
  let host: HTMLDivElement;
  let send: ReturnType<typeof vi.fn<(data: string) => void>>;

  beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    host = document.createElement("div");
    document.body.appendChild(host);
    hostRef = createRef<HTMLDivElement | null>();
    (hostRef as { current: HTMLDivElement | null }).current = host;
    send = vi.fn();
    sendRef = createRef<((data: string) => void) | null>();
    (sendRef as { current: ((data: string) => void) | null }).current = (
      data: string,
    ) => send(data);
    root = createRoot(container);
    act(() => {
      root.render(
        <MobilePtyOverlay
          sendRef={sendRef}
          hostRef={hostRef}
          background="#000"
          foreground="#fff"
          cursor="#fff"
          fontFamily="mono"
          fontSize={16}
        />,
      );
    });
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
    host.remove();
  });

  const getInput = (): HTMLInputElement => {
    const el = container.querySelector("input");
    if (!el) throw new Error("input not found");
    return el as HTMLInputElement;
  };

  const typeInto = (value: string) => {
    const input = getInput();
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  };

  it("streams typed characters to the PTY", () => {
    typeInto("hi");
    expect(send).toHaveBeenCalledWith("hi");
  });

  it("emits DELs on backspace", () => {
    typeInto("ab");
    send.mockClear();
    typeInto("a");
    expect(send).toHaveBeenCalledWith(DEL);
  });

  it("submits (text + CR) on Enter keydown", () => {
    typeInto("hello");
    send.mockClear();
    const input = getInput();
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(send).toHaveBeenCalledWith("\r");
    expect(input.value).toBe("");
  });

  it("submits on beforeinput insertLineBreak (Gboard path)", () => {
    typeInto("hey");
    send.mockClear();
    const input = getInput();
    const ev = new InputEvent("beforeinput", {
      inputType: "insertLineBreak",
      bubbles: true,
      cancelable: true,
    });
    input.dispatchEvent(ev);
    expect(send).toHaveBeenCalledWith("\r");
    expect(ev.defaultPrevented).toBe(true);
  });

  it("submits on beforeinput insertText with literal newline", () => {
    typeInto("yo");
    send.mockClear();
    const input = getInput();
    input.dispatchEvent(
      new InputEvent("beforeinput", {
        inputType: "insertText",
        data: "\n",
        bubbles: true,
        cancelable: true,
      }),
    );
    expect(send).toHaveBeenCalledWith("\r");
  });

  it("does not send while an IME composition is open", () => {
    const input = getInput();
    input.dispatchEvent(new Event("compositionstart", { bubbles: true }));
    typeInto("あ");
    expect(send).not.toHaveBeenCalled();
    input.dispatchEvent(new Event("compositionend", { bubbles: true }));
    expect(send).toHaveBeenCalledWith("あ");
  });

  it("no-ops when sendRef is null (StrictMode double-mount)", () => {
    (sendRef as { current: ((data: string) => void) | null }).current = null;
    expect(() => typeInto("x")).not.toThrow();
  });

  it("focuses the overlay on a plain click in the host", () => {
    const input = getInput();
    input.blur();
    host.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(document.activeElement).toBe(input);
  });

  it("skips focusing when the click lands on an interactive child", () => {
    const button = document.createElement("button");
    host.appendChild(button);
    const input = getInput();
    input.blur();
    button.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(document.activeElement).not.toBe(input);
  });
});
