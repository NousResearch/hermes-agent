// @vitest-environment jsdom
// Issue #156404: unknown dashboard paths used to render a blank pane (null
// while plugins load) and then silently redirect to /sessions — never a 404.
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, describe, expect, it } from "vitest";

import { UnknownRouteFallback } from "./App";

let root: Root | null = null;
let container: HTMLDivElement | null = null;

function renderAt(path: string, pluginsLoading: boolean) {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => {
    root!.render(
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route
            path="*"
            element={<UnknownRouteFallback pluginsLoading={pluginsLoading} />}
          />
          <Route path="/sessions" element={<p>sessions page</p>} />
        </Routes>
      </MemoryRouter>,
    );
  });
  return container;
}

afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
  root = null;
  container = null;
});

describe("unknown dashboard routes", () => {
  it("renders a 404 state naming the unmatched path instead of a blank pane", () => {
    const el = renderAt("/definitely-not-a-page", false);
    expect(el.textContent).toContain("404");
    expect(el.textContent).toContain("Page not found");
    expect(el.textContent).toContain("/definitely-not-a-page");
    // Not the old silent redirect: the sessions page must not render.
    expect(el.textContent).not.toContain("sessions page");
  });

  it("offers a way back to /sessions from the 404 state", async () => {
    const el = renderAt("/definitely-not-a-page", false);
    const button = Array.from(el.querySelectorAll("button")).find(
      (b) => b.textContent?.trim() === "Back to sessions",
    );
    expect(button).toBeDefined();
    await act(async () => {
      button!.click();
    });
    expect(el.textContent).toContain("sessions page");
  });

  it("shows a loading state (not blank, not a premature 404) while plugin routes register", () => {
    const el = renderAt("/some-plugin-tab", true);
    expect(el.textContent).toContain("Loading");
    expect(el.textContent).not.toContain("404");
    expect(el.querySelector("[aria-busy='true']")).not.toBeNull();
  });
});
