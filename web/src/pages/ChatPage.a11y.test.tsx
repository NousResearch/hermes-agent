// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Static on purpose: a dynamic import inside a test charges ChatPage's cold
// module transform to that test's timeout, and a test that times out mid-import
// resumes later and opens a second socket inside the next test.
import ChatPage from "./ChatPage";
import { Terminal } from "@xterm/xterm";
import { HermesConsoleModal } from "@/components/HermesConsoleModal";

/**
 * Behaviour tests for the chat composer's screen-reader accessibility
 * (#36784). Unlike source-text assertions, these render ChatPage and observe
 * what assistive technology would observe:
 *
 *   - the xterm `Terminal` is CONSTRUCTED with `screenReaderMode: true`, the
 *     option that makes xterm create the offscreen textarea VoiceOver/NVDA
 *     need to discover and drive the composer;
 *   - the terminal host element is exposed in the accessibility tree as a
 *     labelled region (`role="region"` + non-empty `aria-label`);
 *   - the single registered custom key handler lets Tab/Shift-Tab escape the
 *     terminal (WCAG 2.1.2 No Keyboard Trap) while passing ordinary keys and
 *     non-keydown events through to the terminal.
 */

// Built in vi.hoisted because ChatPage is imported statically: the mocked
// modules below are constructed before this file's body runs.
const { FakeTerminal, FakeWebglAddon } = vi.hoisted(() => {
  class FakeWebglAddon {
    onContextLoss() {
      return { dispose() {} };
    }
  }

  type KeyEventLike = {
    key: string;
    type: string;
  };

  class FakeTerminal {
    static instances: FakeTerminal[] = [];
    static keyHandlers: ((ev: KeyEventLike) => boolean)[] = [];

    options: Record<string, unknown>;
    rows = 24;
    cols = 80;
    parser = {
      registerOscHandler: vi.fn(),
    };
    unicode = { activeVersion: "" };

    constructor(options: Record<string, unknown>) {
      this.options = options;
      FakeTerminal.instances.push(this);
    }

    attachCustomKeyEventHandler(handler: (ev: KeyEventLike) => boolean) {
      FakeTerminal.keyHandlers.push(handler);
      return true;
    }

    attachCustomWheelEventHandler() {
      return true;
    }

    clearSelection() {}

    clearTextureAtlas() {}

    dispose() {}

    focus() {}

    getSelection() {
      return "";
    }

    loadAddon() {}

    onData() {
      return { dispose() {} };
    }

    onResize() {
      return { dispose() {} };
    }

    onScroll() {
      return { dispose() {} };
    }

    get buffer() {
      return { active: { baseY: 0, viewportY: 0 } };
    }

    scrollToBottom() {}

    open() {}

    paste() {}

    refresh() {}

    write() {}
  }

  return { FakeTerminal, FakeWebglAddon };
});

const apiMocks = vi.hoisted(() => ({
  buildWsUrl: vi.fn(async () => "ws://localhost/api/pty?channel=chat-1"),
}));

vi.mock("@/lib/chatImagePaste", () => ({
  imageFilesFromTransfer: () => [],
  transferMayContainImage: () => false,
  uploadChatImage: vi.fn(),
}));
vi.mock("@xterm/addon-webgl", () => ({ WebglAddon: FakeWebglAddon }));
vi.mock("@xterm/xterm", () => ({
  Terminal: vi.fn(function (options: Record<string, unknown>) {
    return new FakeTerminal(options);
  }),
}));
vi.mock("@/components/ChatSidebar", () => ({
  ChatSidebar: () => null,
}));
vi.mock("@/components/ChatSessionList", () => ({
  ChatSessionList: () => null,
}));
vi.mock("@/plugins", () => ({
  PluginSlot: () => null,
}));
vi.mock("@/contexts/usePageHeader", () => ({
  usePageHeader: () => ({ setEnd: vi.fn(), setTitle: vi.fn() }),
}));
vi.mock("@/contexts/useProfileScope", () => ({
  useProfileScope: () => ({ profile: "" }),
}));
vi.mock("@/themes", () => ({
  useTheme: () => ({ theme: { terminalBackground: "#000000" } }),
}));
vi.mock("@/i18n", () => ({
  useI18n: () => ({
    t: {
      app: {
        closeModelTools: "Close model tools",
        modelToolsSheetSubtitle: "Tools",
        modelToolsSheetTitle: "Model",
      },
    },
  }),
}));
vi.mock("@/lib/dashboard-auth-reload", () => ({
  maybeReloadForLoopbackWsAuthFailure: vi.fn(() => false),
}));
vi.mock("@/lib/api", () => ({
  api: apiMocks,
  buildWsUrl: apiMocks.buildWsUrl,
}));

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  static OPEN = 1;

  binaryType = "blob";
  onclose: ((event: { code: number; reason: string; wasClean: boolean }) => void) | null = null;
  onmessage: ((event: { data: ArrayBuffer | string }) => void) | null = null;
  onopen: (() => void) | null = null;
  readyState = FakeWebSocket.OPEN;
  url: string;

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }

  close() {
    this.readyState = 3;
  }

  send = vi.fn();
}

let container: HTMLDivElement;
let root: Root;

const localStorageMock = (() => {
  let store: Record<string, string> = {};
  return {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => {
      store[key] = String(value);
    },
    removeItem: (key: string) => {
      delete store[key];
    },
    clear: () => {
      store = {};
    },
  };
})();

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

async function render(ui: ReactNode) {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root.render(ui));
}

beforeEach(() => {
  FakeTerminal.instances = [];
  FakeTerminal.keyHandlers = [];
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
  vi.stubGlobal(
    "ResizeObserver",
    class {
      disconnect() {}
      observe() {}
      unobserve() {}
    },
  );
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
    cb(0);
    return 1;
  });
  vi.stubGlobal("cancelAnimationFrame", () => {});
  vi.stubGlobal("matchMedia", () => ({
    addEventListener() {},
    addListener() {},
    matches: false,
    media: "",
    removeEventListener() {},
    removeListener() {},
  }));
  vi.stubGlobal("crypto", {
    getRandomValues: (values: Uint8Array) => {
      values.fill(7);
      return values;
    },
    randomUUID: () => "chat-a11y-test-id",
  });

  Object.defineProperty(window, "visualViewport", {
    configurable: true,
    value: { addEventListener() {}, removeEventListener() {}, width: 1280 },
  });
  Object.defineProperty(window, "__HERMES_SESSION_TOKEN__", {
    configurable: true,
    value: "stale-token",
    writable: true,
  });
  Object.defineProperty(window, "__HERMES_AUTH_REQUIRED__", {
    configurable: true,
    value: false,
    writable: true,
  });
  Object.defineProperty(window.navigator, "clipboard", {
    configurable: true,
    value: {
      readText: vi.fn(async () => ""),
      writeText: vi.fn(async () => {}),
    },
  });
  vi.stubGlobal("localStorage", localStorageMock);
  localStorageMock.clear();
});

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  vi.unstubAllGlobals();
});

describe("ChatPage composer screen-reader accessibility (#36784)", () => {
  it("constructs the xterm Terminal with screenReaderMode so AT gets an editable textarea", async () => {
    await render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatPage isActive />
      </MemoryRouter>,
    );

    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    expect(FakeTerminal.instances).toHaveLength(1);
    // The constructor option, not a post-hoc DOM patch: xterm only creates
    // the offscreen textarea screen readers need when this is true.
    expect(FakeTerminal.instances[0].options.screenReaderMode).toBe(true);
  });

  it("exposes the terminal host as a labelled region in the accessibility tree", async () => {
    await render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatPage isActive />
      </MemoryRouter>,
    );

    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    const host = container.querySelector(".hermes-chat-xterm-host");
    expect(host).not.toBeNull();
    expect(host!.getAttribute("role")).toBe("region");
    expect(host!.getAttribute("aria-label")).toBeTruthy();
  });

  it("lets Tab escape the terminal from the single registered key handler", async () => {
    await render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatPage isActive />
      </MemoryRouter>,
    );

    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    // xterm stores ONE custom key handler per Terminal; a second registration
    // silently replaces the first (this exact regression shipped in the first
    // revision of #59091). Assert the count so the clipboard handler can
    // never be overwritten by a well-meaning addition.
    expect(FakeTerminal.keyHandlers).toHaveLength(1);

    const handler = FakeTerminal.keyHandlers[0];
    // Tab must be returned to the browser (handler returns false) so focus
    // can leave the terminal — WCAG 2.1.2 No Keyboard Trap.
    expect(handler({ key: "Tab", type: "keydown" })).toBe(false);
    expect(handler({ key: "Tab", type: "keyup" })).toBe(true);
    // Ordinary typing still flows into the terminal untouched.
    expect(handler({ key: "a", type: "keydown" })).toBe(true);
  });
});

describe("Firefox dead keys (#156070)", () => {
  it.each(["chat", "console"])("forwards only committed dead-key text in %s", async (surface) => {
    const { Terminal: Xterm } = await vi.importActual<typeof import("@xterm/xterm")>(
      "@xterm/xterm",
    );
    vi.mocked(Terminal).mockImplementationOnce(function (options) {
      return new Xterm(options);
    });
    const canvas = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    try {
      await render(
        <MemoryRouter initialEntries={["/chat"]}>
          {surface === "chat" ? <ChatPage isActive /> : <HermesConsoleModal open onClose={vi.fn()} />}
        </MemoryRouter>,
      );
      await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
      const socket = FakeWebSocket.instances[0];
      await act(async () => socket.onopen?.());
      socket.send.mockClear();
      const input = document.querySelector<HTMLTextAreaElement>(".xterm-helper-textarea");
      if (!input) throw new Error("xterm did not create its input textarea");
      vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });

      // Firefox delivers the second keydown while the provisional accent is
      // still in the textarea. xterm must wait for the committed character.
      const compose = async (accent: string, key: string, committed: string) => {
        input.dispatchEvent(new KeyboardEvent("keydown", { key: "Dead" }));
        input.dispatchEvent(new CompositionEvent("compositionstart"));
        input.dispatchEvent(new CompositionEvent("compositionupdate", { data: accent }));
        input.value += accent;
        await vi.advanceTimersByTimeAsync(0);
        input.dispatchEvent(new KeyboardEvent("keydown", {
          key,
          keyCode: key.toUpperCase().charCodeAt(0),
          isComposing: true,
          cancelable: true,
        }));
        input.dispatchEvent(new CompositionEvent("compositionupdate", { data: committed }));
        input.value = input.value.slice(0, -1) + committed;
        input.dispatchEvent(new CompositionEvent("compositionend", { data: committed }));
        await vi.advanceTimersByTimeAsync(0);
      };

      await compose("¨", " ", '"');
      await compose("¨", "e", "ë");
      await compose("´", "e", "é");
      await compose("´", "e", "é");
      input.dispatchEvent(new KeyboardEvent("keypress", { key: "n", charCode: 110, which: 110 }));
      // Include any delayed composition fallback in the observed output.
      await vi.advanceTimersByTimeAsync(50);

      if (surface === "console") {
        await act(async () => {
          input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", keyCode: 13 }));
        });
        expect(socket.send).toHaveBeenCalledExactlyOnceWith(
          JSON.stringify({ type: "input", line: '"ëéén' }),
        );
      } else {
        expect(socket.send.mock.calls.map(([data]) => data).join("")).toBe('"ëéén');
      }
    } finally {
      vi.useRealTimers();
      canvas.mockRestore();
    }
  });
});
