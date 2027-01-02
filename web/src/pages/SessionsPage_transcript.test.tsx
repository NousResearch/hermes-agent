// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";

import { I18nProvider } from "@/i18n";
import { useTranscript } from "@/lib/use-session-transcript";
import { SessionTranscript } from "./SessionsPage_transcript";

// The API client and the Markdown renderer are the real ones: only fetch is replaced.
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PICTURE = [
  { type: "text", text: "Which plant is this?" },
  { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
];
const SCREENSHOT = { type: "image_url", image_url: { url: "data:image/png;base64,BBBB" } };
const SESSION = { id: "s1", profile: "default", message_count: 3, last_active: 1 };

/** Like the route: stored parts as they are, or one string per row with inline_images=false. */
function answer(url: URL) {
  const text = url.searchParams.get("inline_images") === "false";
  const older = url.searchParams.get("before_cursor") === "c1";
  const messages = older
    ? [
        { role: "user", content: text ? "Which plant is this?\n[image]" : PICTURE },
        { role: "tool", tool_name: "screenshot", content: text ? "[image]" : SCREENSHOT },
        { role: "assistant", content: null },
      ]
    : [{ role: "user", content: text ? "And this plant?\n[image]" : PICTURE }];
  return { session_id: "s1", messages, pagination: { next_cursor: older ? null : "c1" } };
}

function Row({ search, messageCount = SESSION.message_count }: { search?: string; messageCount?: number }) {
  const transcript = useTranscript({ ...SESSION, message_count: messageCount }, true);
  return <SessionTranscript {...transcript} highlight={search} />;
}

let root: Root | undefined;

afterEach(async () => {
  await act(async () => root?.unmount());
  document.body.replaceChildren();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("picture questions in a transcript (#173342)", () => {
  it.each([["no search", undefined], ["search open", "plant"]])(
    "pages back to an archived one, %s",
    async (_name, search) => {
      Element.prototype.scrollIntoView = vi.fn();
      vi.stubGlobal("fetch", vi.fn(async (target: string | URL) => {
        const url = new URL(String(target), window.location.origin);
        return Response.json(url.pathname.endsWith("/messages") ? answer(url) : {});
      }));
      const container = document.body.appendChild(document.createElement("div"));
      root = createRoot(container);
      await act(async () => root!.render(<I18nProvider><Row search={search} /></I18nProvider>));

      await vi.waitFor(() => expect(container.textContent).toContain("And this plant?"));
      await act(async () => container.querySelector("button")!.click());
      await vi.waitFor(() => expect(container.textContent).toContain("Which plant is this?"));

      expect(container.textContent).toContain("[image]");
      expect(container.querySelectorAll("[data-search-hit]")).toHaveLength(search ? 2 : 0);
    },
  );
});

describe("while an earlier page is loading (#173342)", () => {
  /** Two pages; the older one arrives when the returned function is called. */
  async function openLongChat() {
    const waiting: Array<() => void> = [];
    vi.stubGlobal("fetch", vi.fn(async (target: string | URL) => {
      const url = new URL(String(target), window.location.origin);
      if (!url.pathname.endsWith("/messages")) return Response.json({});
      const older = url.searchParams.has("before_cursor");
      if (older) await new Promise<void>((resolve) => waiting.push(resolve));
      const messages = older
        ? [{ role: "user", content: "oldest question" }]
        : [
            { role: "assistant", content: "newer answer", tool_calls: [{ id: "c", function: { name: "terminal", arguments: "{}" } }] },
            { role: "user", content: "newest question" },
          ];
      return Response.json({ session_id: "s1", messages, pagination: { next_cursor: older ? null : "c1" } });
    }));
    const container = document.body.appendChild(document.createElement("div"));
    root = createRoot(container);
    const expand = (open: boolean) =>
      act(async () => root!.render(<I18nProvider><CollapsibleRow open={open} /></I18nProvider>));
    await expand(true);
    await vi.waitFor(() => expect(container.textContent).toContain("newest question"));
    const earlier = () => [...container.querySelectorAll("button")].find((el) => el.textContent?.includes("Show earlier"))!;
    return { arrive: () => act(async () => waiting.forEach((resolve) => resolve())), container, earlier, expand };
  }

  function CollapsibleRow({ open }: { open: boolean }) {
    const transcript = useTranscript(SESSION, open);
    return open ? <SessionTranscript {...transcript} /> : null;
  }

  it("shows it once after the row was collapsed and opened again", async () => {
    const { arrive, container, earlier, expand } = await openLongChat();
    await act(async () => earlier().click());
    await expand(false);
    await expand(true);
    await act(async () => earlier().click());
    await arrive();

    await vi.waitFor(() => expect(container.textContent).toContain("oldest question"));
    expect(container.textContent!.split("oldest question")).toHaveLength(2);
  });

  it("keeps the reading position when a tool call was opened meanwhile", async () => {
    // jsdom has no layout: a row of the list is 100 px, an open tool call adds 300.
    const height = (el: Element) => 100 + (el.querySelector("pre") ? 300 : 0);
    const sum = (els: Element[]) => els.reduce((total, el) => total + height(el), 0);
    vi.spyOn(HTMLElement.prototype, "offsetTop", "get").mockImplementation(function (this: HTMLElement) {
      const above = [...(this.parentElement?.children ?? [])];
      return this.matches(".overflow-y-auto > *") ? sum(above.slice(0, above.indexOf(this))) : 0;
    });
    vi.spyOn(Element.prototype, "scrollHeight", "get").mockImplementation(function (this: Element) {
      return sum([...this.children]);
    });
    const { arrive, container, earlier } = await openLongChat();
    const list = container.querySelector<HTMLElement>(".overflow-y-auto")!;
    const read = [...list.children].at(-1) as HTMLElement;
    const onScreen = () => read.offsetTop - list.scrollTop;

    await act(async () => earlier().click());
    await act(async () => container.querySelector<HTMLElement>('[aria-label$="tool call terminal"]')!.click());
    list.scrollTop = 250;
    const before = onScreen();
    await arrive();

    await vi.waitFor(() => expect(container.textContent).toContain("oldest question"));
    expect(onScreen()).toBe(before);
  });
});

it("refreshes the expanded transcript on a new turn without dropping older pages", async () => {
  let latest = ["latest question"];
  const fetchMessages = vi.fn(async (target: string | URL) => {
    const url = new URL(String(target), window.location.origin);
    const older = url.searchParams.has("before_cursor");
    const contents = older ? ["first question"] : latest;
    return Response.json({
      session_id: SESSION.id,
      messages: contents.map((content) => ({ role: "user", content })),
      pagination: { next_cursor: older ? null : "c1" },
    });
  });
  vi.stubGlobal("fetch", fetchMessages);
  const container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  const render = (messageCount: number) =>
    act(async () => root!.render(<I18nProvider><Row messageCount={messageCount} /></I18nProvider>));
  await render(2);
  await act(async () => container.querySelector("button")!.click());
  expect(container.textContent).toContain("first question");

  latest = ["latest question", "new gateway turn"];
  await render(3);

  expect(container.textContent).toMatch(/first question.*latest question.*new gateway turn/s);
  expect(container.querySelector("button")).toBeNull();
});
