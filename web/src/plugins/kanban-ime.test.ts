// @vitest-environment jsdom
// The kanban plugin acts on Enter and Escape in its dialogs, comment box and inline editors. While
// an input method is composing (Korean, Japanese, Chinese) those keys belong to the IME: acting on
// them submits the text twice or drops the draft. This loads the shipped bundle through the real
// plugin SDK, renders the component it registers, and types into it.

import { createRequire } from "node:module";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { act, createElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import { exposePluginSDK, getPluginComponent } from "./registry";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const TASK = {
  id: "t_1",
  title: "Existing task",
  status: "todo",
  assignee: "worker",
  priority: 3,
  workspace_kind: "scratch",
};

// What the browser reports for a key the IME is still using. Chrome on macOS sends the first form
// during the composition; Safari sends the second for the commit key, after compositionend.
const IME_KEYS: Array<[string, KeyboardEventInit]> = [
  ["isComposing", { isComposing: true }],
  ["keyCode 229", { keyCode: 229 }],
];

let writes: Array<{ request: string; body: unknown }>;
let root: Root;
let container: HTMLElement;

function respond(path: string): unknown {
  if (path.endsWith("/config")) return { render_markdown: false };
  if (path.endsWith("/boards")) {
    return { current: "default", boards: [{ slug: "default", name: "Default" }] };
  }
  if (path.endsWith("/board")) {
    return { columns: [{ name: "todo", tasks: [TASK] }], tenants: [], assignees: [], latest_event_id: 0 };
  }
  if (path.endsWith(`/tasks/${TASK.id}`)) {
    return {
      task: TASK, comments: [], events: [], attachments: [], runs: [],
      links: { parents: [], children: [] },
    };
  }
  return {};
}

function find<T extends HTMLElement = HTMLElement>(selector: string): T | null {
  return document.querySelector<T>(selector);
}

function get<T extends HTMLElement = HTMLElement>(selector: string): T {
  const el = find<T>(selector);
  if (!el) throw new Error(`nothing matches ${selector}`);
  return el;
}

async function click(selector: string) {
  await act(async () => get(selector).click());
}

async function type(selector: string, text: string) {
  const field = get<HTMLInputElement | HTMLTextAreaElement>(selector);
  const proto = field instanceof HTMLTextAreaElement ? HTMLTextAreaElement : HTMLInputElement;
  await act(async () => {
    // React tracks the value it rendered, so the DOM setter has to be called directly.
    Object.getOwnPropertyDescriptor(proto.prototype, "value")!.set!.call(field, text);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function press(selector: string, key: "Enter" | "Escape", init: KeyboardEventInit = {}) {
  const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init });
  await act(async () => {
    get(selector).dispatchEvent(event);
  });
}

beforeAll(() => {
  exposePluginSDK();
  // require() runs the bundle as shipped; import() would send it through the web build's transforms.
  createRequire(import.meta.url)("../../../plugins/kanban/dashboard/dist/index.js");
});

beforeEach(async () => {
  writes = [];
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("fetch", async (input: string, init?: RequestInit) => {
    const { pathname } = new URL(input, "http://dashboard.test");
    if (init?.method && init.method !== "GET") {
      const request = `${init.method} ${pathname.replace("/api/plugins/kanban", "")}`;
      writes.push({ request, body: JSON.parse(String(init.body)) });
    }
    return new Response(JSON.stringify(respond(pathname)), { status: 200 });
  });
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => root.render(createElement(getPluginComponent("kanban")!)));
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

describe("new-task dialog", () => {
  const TITLE = ".hermes-kanban-create-dialog textarea";

  beforeEach(() => click(".hermes-kanban-column-add"));

  it.each(IME_KEYS)("keeps the draft on an IME Enter or Escape (%s)", async (_name, ime) => {
    await type(TITLE, "회의록 정리");
    await press(TITLE, "Enter", ime);
    await press(TITLE, "Escape", ime);
    expect(writes).toEqual([]);
    expect(get<HTMLTextAreaElement>(TITLE).value).toBe("회의록 정리");
  });

  it("creates the task on an ordinary Enter", async () => {
    await type(TITLE, "회의록 정리");
    await press(TITLE, "Enter");
    expect(writes).toEqual([
      { request: "POST /tasks", body: expect.objectContaining({ title: "회의록 정리" }) },
    ]);
  });

  it("closes on an ordinary Escape", async () => {
    await press(TITLE, "Escape");
    expect(find(TITLE)).toBeNull();
  });
});

describe("board settings dialog", () => {
  const NAME = ".hermes-kanban-dialog input";

  beforeEach(() => click('[title^="Board settings"]'));

  it.each(IME_KEYS)("keeps the draft on an IME Escape (%s)", async (_name, ime) => {
    await type(NAME, "회의");
    await press(NAME, "Escape", ime);
    expect(get<HTMLInputElement>(NAME).value).toBe("회의");
  });

  it("closes on an ordinary Escape", async () => {
    await press(NAME, "Escape");
    expect(find(NAME)).toBeNull();
  });
});

describe("task drawer", () => {
  const DRAWER = ".hermes-kanban-drawer";
  const COMMENT = ".hermes-kanban-drawer-comment-row input";

  beforeEach(() => click(`[data-task-id="${TASK.id}"]`));

  it.each(IME_KEYS)("keeps the comment and stays open on an IME Enter or Escape (%s)", async (_name, ime) => {
    await type(COMMENT, "확인했어요");
    await press(COMMENT, "Enter", ime);
    await press(COMMENT, "Escape", ime);
    expect(writes).toEqual([]);
    expect(get<HTMLInputElement>(COMMENT).value).toBe("확인했어요");
  });

  it("posts the comment on an ordinary Enter", async () => {
    await type(COMMENT, "확인했어요");
    await press(COMMENT, "Enter");
    expect(writes).toEqual([
      { request: `POST /tasks/${TASK.id}/comments`, body: { body: "확인했어요" } },
    ]);
  });

  it("closes on an ordinary Escape", async () => {
    await press(COMMENT, "Escape");
    expect(find(DRAWER)).toBeNull();
  });

  describe.each([
    ["title", ".hermes-kanban-drawer-title-text", ".hermes-kanban-edit-row input", "회의", { title: "회의" }],
    ["assignee", '[title="Click to edit assignee"]', ".hermes-kanban-meta-row input", "담당", { assignee: "담당" }],
    ["priority", '.hermes-kanban-meta-row [title="Click to edit"]', '.hermes-kanban-meta-row input[type="number"]', "7", { priority: 7 }],
    [
      "model", '[title^="Click to override the model"]', ".hermes-kanban-meta-row input", "모델",
      { model_override: "모델" },
    ],
  ])("%s editor", (_field, open, input, text, patch) => {
    beforeEach(() => click(open));

    it.each(IME_KEYS)("stays open on an IME Enter or Escape (%s)", async (_name, ime) => {
      await type(input, text);
      await press(input, "Enter", ime);
      await press(input, "Escape", ime);
      expect(writes).toEqual([]);
      expect(get<HTMLInputElement>(input).value).toBe(text);
    });

    it("saves on an ordinary Enter", async () => {
      await type(input, text);
      await press(input, "Enter");
      expect(writes).toEqual([{ request: `PATCH /tasks/${TASK.id}`, body: patch }]);
    });

    it("cancels on an ordinary Escape", async () => {
      await press(input, "Escape");
      expect(find(input)).toBeNull();
      expect(writes).toEqual([]);
    });
  });
});
