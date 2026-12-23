// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const HASH = "sha256:reviewed";
const skill = {
  name: "notes",
  description: "Notes",
  source: "github",
  identifier: "sample/docs/notes",
  trust_level: "community",
  repo: null,
  tags: [],
};

const requests = vi.hoisted(() => [] as { url: string; body: unknown }[]);
const scope = vi.hoisted(() => ({ profile: "work" }));

vi.mock("@/contexts/useProfileScope", () => ({
  useProfileScope: () => ({
    profile: scope.profile,
    currentProfile: "default",
    profiles: [],
    setProfile: vi.fn(),
  }),
}));
vi.mock("@/contexts/usePageHeader", () => ({
  usePageHeader: () => ({ setAfterTitle: vi.fn(), setEnd: vi.fn(), setTitle: vi.fn() }),
}));
vi.mock("@/components/ToolsetConfigDrawer", () => ({ ToolsetConfigDrawer: () => null }));
vi.mock("@/components/SkillEditorDialog", () => ({ SkillEditorDialog: () => null }));
vi.mock("@/plugins", () => ({ PluginSlot: () => null }));
vi.mock("@nous-research/ui/ui/components/dialog", () => ({
  Dialog: ({ open, children }: { open?: boolean; children?: ReactNode }) =>
    open ? <div data-testid="detail">{children}</div> : null,
  DialogContent: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  DialogDescription: ({ children }: { children?: ReactNode }) => <p>{children}</p>,
  DialogHeader: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  DialogTitle: ({ children }: { children?: ReactNode }) => <h2>{children}</h2>,
}));

import { I18nProvider } from "@/i18n";
import SkillsPage from "./SkillsPage";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let container: HTMLDivElement;
let root: Root;
let preview: () => Promise<Response>;

const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });
const previewWith = (content_hash: string | null) => async () =>
  json({ ...skill, skill_md: "# April", files: ["SKILL.md"], content_hash });

function button(scopeEl: ParentNode, label: string) {
  const found = [...scopeEl.querySelectorAll("button")].find((b) => b.textContent?.trim() === label);
  expect(found, label).toBeTruthy();
  return found as HTMLButtonElement;
}
const detail = () => container.querySelector('[data-testid="detail"]') as HTMLElement;
const click = (el: HTMLElement) => act(async () => el.click());
const sent = (path: string) => requests.filter((r) => r.url.includes(path));

async function render() {
  await act(async () =>
    root.render(
      <I18nProvider>
        <MemoryRouter initialEntries={["/skills"]}>
          <SkillsPage />
        </MemoryRouter>
      </I18nProvider>,
    ),
  );
}

async function openHub() {
  await render();
  const tab = [...container.querySelectorAll("button")].find((b) => /browse hub/i.test(b.textContent ?? ""));
  await click(tab as HTMLButtonElement);
}

beforeEach(() => {
  requests.length = 0;
  scope.profile = "work";
  preview = previewWith(HASH);
  vi.stubGlobal("fetch", async (input: string, init?: RequestInit) => {
    const url = String(input);
    requests.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (url.includes("/hub/preview")) return preview();
    if (url.includes("/hub/sources")) return json({ sources: [], index_available: true, featured: [skill], installed: {} });
    if (url.includes("/hub/scan"))
      return json({ ...skill, verdict: "safe", summary: "", policy: "allow", policy_reason: "", findings: [], severity_counts: {} });
    if (url.includes("/hub/install")) return json({ ok: true, pid: 1, name: "skills-install-notes" });
    if (url.includes("/actions/")) return json({ lines: [], running: false });
    return json([]);
  });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

describe("SkillsPage reviewed install", () => {
  it("scans and installs exactly the previewed files in the selected profile", async () => {
    await openHub();
    await click(button(container, "Details"));
    await click(button(detail(), "Security scan"));
    await click(button(detail(), "Install"));

    expect(sent("/hub/preview")[0].url).toContain("profile=work");
    const scan = new URL(sent("/hub/scan")[0].url, "http://localhost").searchParams;
    expect([scan.get("expected_hash"), scan.get("profile")]).toEqual([HASH, "work"]);
    expect(sent("/hub/install").map((r) => r.body)).toEqual([
      { identifier: skill.identifier, profile: "work", expected_hash: HASH },
    ]);
  });

  it.each([
    ["the preview failed", async () => new Response("down", { status: 502 })],
    ["the preview has no installable files", previewWith(null)],
  ])("offers no scan or install when %s", async (_why, response) => {
    preview = response;
    await openHub();
    await click(button(container, "Details"));
    expect(button(detail(), "Security scan").disabled).toBe(true);
    expect(button(detail(), "Install").disabled).toBe(true);
  });

  it("drops the preview when the selected profile changes", async () => {
    await openHub();
    await click(button(container, "Details"));
    expect(button(detail(), "Install").disabled).toBe(false);

    preview = () => new Promise<Response>(() => {});
    scope.profile = "home";
    await render();

    expect(sent("/hub/preview").at(-1)?.url).toContain("profile=home");
    expect(button(detail(), "Install").disabled).toBe(true);
  });

  it("installs the latest version straight from a card", async () => {
    await openHub();
    await click(button(container, "Install"));
    expect(sent("/hub/install").map((r) => r.body)).toEqual([
      { identifier: skill.identifier, profile: "work" },
    ]);
  });
});
