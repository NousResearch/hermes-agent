// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import ProfilesPage from "./ProfilesPage";

vi.mock("@/contexts/usePageHeader", () => ({ usePageHeader: () => ({ setEnd: vi.fn() }) }));
vi.mock("@/contexts/useProfileScope", () => ({ useProfileScope: () => ({ setProfile: vi.fn() }) }));

const MESSAGE =
  "Deletion of profile 'gone' did not finish: /profiles/gone still holds its files. " +
  "Finish it with `hermes profile delete gone`, or keep it with `hermes profile rename gone <new-name>`.";

let root: Root;
let container: HTMLDivElement;
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  vi.stubGlobal("matchMedia", () => ({ matches: true }));
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (url === "/api/profiles") {
      return new Response(JSON.stringify({
        profiles: [],
        unfinished_deletes: [{ message: MESSAGE, name: "gone", path: "/profiles/gone" }],
      }));
    }
    if (url === "/api/profiles/active") return new Response(JSON.stringify({ active: "default", current: "default" }));
    throw new Error(`Unexpected request: ${url}`);
  }));
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  container.remove();
  vi.unstubAllGlobals();
});

it("names a profile whose delete did not finish, with the commands that finish or keep it", async () => {
  await act(async () => { root.render(<MemoryRouter><ProfilesPage /></MemoryRouter>); });

  const notice = Array.from(container.querySelectorAll('[role="status"]')).find((el) =>
    el.textContent?.includes(MESSAGE),
  );
  expect(notice?.textContent).toContain("Delete did not finish");
  expect(notice?.textContent).toContain("gone");
  expect(notice?.textContent).toContain(MESSAGE);
});
