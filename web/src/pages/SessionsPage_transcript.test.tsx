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

function Row({ search }: { search?: string }) {
  return <SessionTranscript {...useTranscript("s1", "default", true)} highlight={search} />;
}

let root: Root | undefined;

afterEach(async () => {
  await act(async () => root?.unmount());
  document.body.replaceChildren();
  vi.unstubAllGlobals();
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
