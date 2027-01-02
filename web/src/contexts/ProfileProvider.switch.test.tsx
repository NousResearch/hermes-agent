// @vitest-environment jsdom
// The plugin SDK's switchProfile moves the same scope and ?profile= URL as the
// sidebar switcher does.

import { afterEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter, useLocation } from "react-router";

vi.mock("@/lib/api", () => ({
  api: {
    getProfiles: async () => ({
      profiles: [{ name: "default" }, { name: "alpha" }, { name: "beta" }],
    }),
    getActiveProfile: async () => ({ current: "default", active: "default" }),
  },
  setManagementProfile: () => {},
}));

import { ProfileProvider } from "./ProfileProvider";
import { useProfileScope } from "./useProfileScope";
import { switchProfile } from "@/plugins/profile-switch";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

let container: HTMLDivElement;
let root: Root;

function Probe() {
  const { profile } = useProfileScope();
  const { pathname, search } = useLocation();
  return <i data-profile={profile} data-url={pathname + search} />;
}

function seen() {
  const probe = container.querySelector("i")!;
  return { profile: probe.dataset.profile, url: probe.dataset.url };
}

async function mount(initialEntry: string) {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () =>
    root.render(
      <MemoryRouter initialEntries={[initialEntry]}>
        <ProfileProvider>
          <Probe />
        </ProfileProvider>
      </MemoryRouter>,
    ),
  );
}

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
});

describe("switchProfile through ProfileProvider", () => {
  it("updates the scope and ?profile= like the sidebar switcher", async () => {
    await mount("/my-plugin");
    await act(async () => switchProfile("alpha"));
    expect(seen()).toEqual({ profile: "alpha", url: "/my-plugin?profile=alpha" });

    await act(async () => switchProfile("default"));
    expect(seen()).toEqual({ profile: "", url: "/my-plugin" });
  });

  it("leaves scope and URL alone for an unknown name", async () => {
    await mount("/my-plugin?profile=beta");
    await expect(switchProfile("ghost")).rejects.toThrow(/Unknown profile/);
    expect(seen()).toEqual({ profile: "beta", url: "/my-plugin?profile=beta" });
  });

  it("rejects once the provider has unmounted", async () => {
    await mount("/my-plugin");
    await act(async () => root.unmount());
    await expect(switchProfile("alpha")).rejects.toThrow(/not ready/);
    root = createRoot(container);
  });
});
