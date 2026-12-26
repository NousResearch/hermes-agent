// @vitest-environment jsdom
// The context-budget card: renders the server's breakdown, never invents a share for an
// unknown window, and surfaces a failed read instead of showing stale/empty numbers.

import { afterEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

import { ContextBudgetCard } from "./ContextBudgetCard";
import { formatBytes, formatTokenCount, windowShare } from "@/lib/context-budget";
import type { ContextBudgetResponse } from "@/lib/api";

let root: Root | null = null;

const PAYLOAD: ContextBudgetResponse = {
  model: "test-model",
  platform: "cli",
  context: {
    estimated: true,
    context_length: 200_000,
    categories: [
      { id: "system_prompt", label: "System prompt", tokens: 12_345, percent_of_window: 6.2 },
      { id: "tool_definitions", label: "Tool schemas", tokens: 30_000, percent_of_window: 15.0 },
      { id: "memory", label: "Memory", tokens: 0, percent_of_window: 0 },
      { id: "skills", label: "Skills index", tokens: 8_000, percent_of_window: 4.0 },
      { id: "conversation", label: "Conversation", tokens: 0, percent_of_window: 0 },
    ],
    total_tokens: 50_345,
    static_tokens: 50_345,
    percent_of_window: 25.2,
    static_percent_of_window: 25.2,
    top_contributors: [],
  },
  skills: {
    installed_count: 87,
    loaded_count: 85,
    total_skill_md_bytes: 2_097_152,
    index_bytes: 12_000,
    top: [
      { name: "big-skill", skill_md_bytes: 4096, index_line_bytes: 120 },
      { name: "no-file", skill_md_bytes: null, index_line_bytes: 80 },
    ],
  },
};

function stubFetch(answer: () => Promise<Response> | Response) {
  vi.stubGlobal("fetch", vi.fn<typeof fetch>(async () => answer()));
}

async function renderCard() {
  const el = document.createElement("div");
  document.body.append(el);
  root = createRoot(el);
  await act(async () => root!.render(<ContextBudgetCard />));
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
  return el;
}

afterEach(async () => {
  await act(async () => root?.unmount());
  root = null;
  document.body.innerHTML = "";
  vi.unstubAllGlobals();
});

describe("formatting", () => {
  it("groups thousands and formats byte sizes", () => {
    expect(formatTokenCount(0)).toBe("0");
    expect(formatTokenCount(12_345)).toBe("12,345");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(2_097_152)).toBe("2.0 MB");
  });

  it("labels a share only when the window is known", () => {
    expect(windowShare(12.34)).toBe("12.3% of window");
    expect(windowShare(0)).toBe("0.0% of window");
    expect(windowShare(null)).toBe("");
  });
});

describe("ContextBudgetCard", () => {
  it("renders every category, the static total and the skills bloat", async () => {
    stubFetch(() => new Response(JSON.stringify(PAYLOAD), { status: 200 }));
    const el = await renderCard();

    const text = el.textContent ?? "";
    expect(text).toContain("Context budget");
    for (const label of ["System prompt", "Tool schemas", "Memory", "Skills index", "Conversation"]) {
      expect(text).toContain(label);
    }
    expect(text).toContain("12,345 tok");
    expect(text).toContain("15.0% of window");
    expect(el.querySelector('[data-testid="context-static-total"]')?.textContent).toContain("50,345 tok");
    expect(text).toContain("87 skills installed");
    expect(text).toContain("85 loaded");
    expect(text).toContain("2.0 MB of SKILL.md on disk");
    expect(text).toContain("2 installed skill(s) are not in the index");
    expect(text).toContain("big-skill");
    expect(text).toContain("n/a"); // a skill with no SKILL.md on disk is labelled, not zeroed
  });

  it("omits shares and explains when the model window is unknown", async () => {
    stubFetch(() => new Response(JSON.stringify({
      ...PAYLOAD,
      context: {
        ...PAYLOAD.context,
        context_length: 0,
        categories: PAYLOAD.context.categories.map((c) => ({ ...c, percent_of_window: null })),
        percent_of_window: null,
        static_percent_of_window: null,
      },
    }), { status: 200 }));
    const el = await renderCard();

    const text = el.textContent ?? "";
    expect(text).not.toContain("of window");
    expect(text).toContain("Context window unknown for test-model");
    expect(text).toContain("12,345 tok");
  });

  it("surfaces a failed read instead of an empty panel", async () => {
    stubFetch(() => new Response(JSON.stringify({ detail: "boom" }), { status: 500 }));
    const el = await renderCard();

    expect(el.querySelector('[role="alert"]')?.textContent).toContain("Could not read the context budget");
    expect(el.textContent).not.toContain("skills installed");
  });
});
