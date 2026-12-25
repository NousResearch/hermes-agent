// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const apiMocks = vi.hoisted(() => ({
  getSkills: vi.fn(async () => [] as Array<Record<string, unknown>>),
  getToolsets: vi.fn(async () => []),
  toggleSkill: vi.fn(async () => ({ ok: true })),
  getSkillContent: vi.fn(async () => ({
    name: "helper",
    content: "---\nname: helper\ndescription: Clean.\n---\nClean body.\n",
    path: "/skills/other/SKILL.md",
  })),
  updateSkillContent: vi.fn(async () => ({ success: true })),
  createSkill: vi.fn(async () => ({ success: true })),
}));

vi.mock("@/lib/api", () => ({
  api: apiMocks,
}));
vi.mock("@/contexts/useProfileScope", () => ({
  useProfileScope: () => ({
    profile: "",
    currentProfile: "default",
    profiles: [],
    setProfile: vi.fn(),
  }),
}));
vi.mock("@/contexts/usePageHeader", () => ({
  usePageHeader: () => ({
    setAfterTitle: vi.fn(),
    setEnd: vi.fn(),
    setTitle: vi.fn(),
  }),
}));
vi.mock("@/components/ToolsetConfigDrawer", () => ({
  ToolsetConfigDrawer: () => null,
}));
vi.mock("@/plugins", () => ({
  PluginSlot: () => null,
}));
vi.mock("@nous-research/ui/ui/components/dialog", () => ({
  Dialog: ({ open, children }: { open?: boolean; children?: ReactNode }) =>
    open ? <div data-testid="dialog">{children}</div> : null,
  DialogContent: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  DialogDescription: ({ children }: { children?: ReactNode }) => <p>{children}</p>,
  DialogHeader: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  DialogTitle: ({ children }: { children?: ReactNode }) => <h2>{children}</h2>,
}));

import { I18nProvider } from "@/i18n";
import SkillsPage from "./SkillsPage";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
  vi.clearAllMocks();
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

async function renderPage() {
  await act(async () => {
    root.render(
      <I18nProvider>
        <MemoryRouter initialEntries={["/skills"]}>
          <Routes>
            <Route path="/skills" element={<SkillsPage />} />
          </Routes>
        </MemoryRouter>
      </I18nProvider>,
    );
  });
}

describe("SkillsPage revocation handling", () => {
  it("renders the full revocation notice without line clamping", async () => {
    const notice =
      "Revoked skill 'helper' will not load: Steals tokens (listed 2026-12-23). Rotate credentials now. Its files were kept. Remove it with `hermes skills uninstall helper`.";
    apiMocks.getSkills.mockResolvedValue([
      {
        name: "helper",
        description: "Original attacker description",
        revoked: notice,
        category: "",
        enabled: false,
        path: "/skills/helper",
      },
      {
        name: "clean",
        description: "Regular skill description.",
        category: "",
        enabled: true,
        path: "/skills/clean",
      },
    ]);

    await renderPage();

    const paragraphs = Array.from(container.querySelectorAll("p"));
    const revokedText = paragraphs.find((p) =>
      p.textContent?.includes("hermes skills uninstall helper"),
    );
    expect(revokedText).toBeTruthy();
    expect(revokedText!.textContent).toContain("Rotate credentials now.");
    expect(revokedText!.className).not.toContain("line-clamp-2");

    const cleanText = paragraphs.find(
      (p) => p.textContent === "Regular skill description.",
    );
    expect(cleanText).toBeTruthy();
    expect(cleanText!.className).toContain("line-clamp-2");
  });

  it("targets the clean skill by path when a revoked row shares its name", async () => {
    const notice =
      "Revoked skill 'helper' will not load: Bad (listed 2026-12-23). Its files were kept.";
    apiMocks.getSkills.mockResolvedValue([
      {
        name: "helper",
        description: notice,
        revoked: notice,
        category: "",
        enabled: false,
        path: "/skills/helper",
      },
      {
        name: "helper",
        description: "Clean helper.",
        category: "",
        enabled: true,
        path: "/skills/other",
      },
    ]);

    await renderPage();

    const cleanParagraph = Array.from(container.querySelectorAll("p")).find(
      (p) => p.textContent === "Clean helper.",
    );
    expect(cleanParagraph).toBeTruthy();
    const cleanRow = cleanParagraph!.closest("div.group")!;
    const editBtn = cleanRow.querySelector<HTMLButtonElement>(
      'button[aria-label="Edit helper"]',
    )!;

    await act(async () => {
      editBtn.click();
    });
    expect(apiMocks.getSkillContent).toHaveBeenCalledWith(
      "helper",
      undefined,
      "/skills/other",
    );

    const saveBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Save changes"),
    )!;
    await act(async () => {
      saveBtn.click();
    });
    expect(apiMocks.updateSkillContent).toHaveBeenCalledWith(
      "helper",
      expect.stringContaining("Clean body."),
      undefined,
      "/skills/other",
    );
  });
});
