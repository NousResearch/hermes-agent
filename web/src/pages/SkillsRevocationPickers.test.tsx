// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const header = vi.hoisted(() => ({
  setAfterTitle: vi.fn(),
  setEnd: vi.fn(),
  setTitle: vi.fn(),
}));
const apiMocks = vi.hoisted(() => ({
  getSkills: vi.fn(async () => [] as Array<Record<string, unknown>>),
  getToolsets: vi.fn(async () => []),
  getModelOptions: vi.fn(async () => ({ providers: [] })),
  getProfiles: vi.fn(async () => ({ profiles: [{ name: "default", is_default: true }] })),
  getCronJobs: vi.fn(async () => []),
  getCronDeliveryTargets: vi.fn(async () => ({
    targets: [{ id: "local", name: "Local", home_target_set: true, home_env_var: null }],
  })),
}));

vi.mock("@/contexts/usePageHeader", () => ({ usePageHeader: () => header }));
vi.mock("@/contexts/useProfileScope", () => ({
  useProfileScope: () => ({
    profile: "",
    currentProfile: "default",
    profiles: [{ name: "default", is_default: true }],
    setProfile: vi.fn(),
  }),
}));
vi.mock("@/lib/api", () => ({ api: apiMocks }));

import { I18nProvider } from "@/i18n";
import CronPage from "./CronPage";
import ProfileBuilderPage from "./ProfileBuilderPage";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let container: HTMLDivElement;
let headerContainer: HTMLDivElement;
let root: Root;
let headerRoot: Root;

const MIXED_SKILLS = [
  {
    name: "twin",
    description: "Revoked skill 'twin' will not load: Bad.",
    revoked: "Revoked skill 'twin' will not load: Bad.",
    category: "archive",
    enabled: false,
    path: "/skills/archive/twin",
  },
  {
    name: "twin",
    description: "Clean twin skill.",
    category: "work",
    enabled: true,
    path: "/skills/work/twin",
  },
  {
    name: "revoked-only",
    description: "Revoked skill 'revoked-only' will not load: Bad.",
    revoked: "Revoked skill 'revoked-only' will not load: Bad.",
    category: "archive",
    enabled: false,
    path: "/skills/archive/revoked-only",
  },
];

beforeEach(() => {
  vi.clearAllMocks();
  apiMocks.getSkills.mockResolvedValue(MIXED_SKILLS);
  container = document.createElement("div");
  headerContainer = document.createElement("div");
  document.body.append(container, headerContainer);
  root = createRoot(container);
  headerRoot = createRoot(headerContainer);
  header.setEnd.mockImplementation((node: ReactNode) => headerRoot.render(node));
  vi.stubGlobal("matchMedia", () => ({ matches: true }));
});

afterEach(async () => {
  await act(async () => {
    root.unmount();
    headerRoot.unmount();
  });
  container.remove();
  headerContainer.remove();
  vi.unstubAllGlobals();
});

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

describe("Web skill pickers skip revoked rows", () => {
  it("omits revoked skills from ProfileBuilderPage", async () => {
    await act(async () => {
      root.render(
        <I18nProvider>
          <MemoryRouter>
            <ProfileBuilderPage />
          </MemoryRouter>
        </I18nProvider>,
      );
    });
    const input = container.querySelector<HTMLInputElement>("#pb-name")!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "worker");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const skillsStep = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("3. Skills"),
    )!;
    await act(async () => {
      skillsStep.click();
    });
    await flush();

    const keepAllCheckbox = container.querySelector<HTMLElement>('button[role="checkbox"], input[type="checkbox"]')!;
    await act(async () => {
      keepAllCheckbox.click();
    });
    await flush();

    expect(container.textContent).toContain("Clean twin skill.");
    expect(container.textContent).not.toContain("revoked-only");
    expect(container.textContent).not.toContain("Revoked skill 'twin'");
  });

  it("omits revoked skills from CronPage skill picker", async () => {
    await act(async () => {
      root.render(
        <I18nProvider>
          <MemoryRouter>
            <CronPage />
          </MemoryRouter>
        </I18nProvider>,
      );
    });
    await flush();

    const createBtn = Array.from(document.querySelectorAll("button")).find(
      (b) => b.textContent?.trim().toLowerCase() === "create",
    )!;
    await act(async () => {
      createBtn.click();
    });
    await flush();

    const picker = document.querySelector("#cron-skills")!;
    const labels = Array.from(picker.querySelectorAll("label")).map((el) => el.textContent?.trim());
    expect(labels).toEqual(["twin"]);
    expect(picker.textContent).not.toContain("revoked-only");
  });
});
