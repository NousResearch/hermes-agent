import { afterEach, describe, expect, it, vi } from "vitest";
import { registerProfileScope, switchProfile } from "./profile-switch";

const setProfile = vi.fn();
let unregister: (() => void) | undefined;

function register(profile = "") {
  unregister = registerProfileScope({
    profile,
    currentProfile: "default",
    profiles: ["default", "alpha", "beta"],
    setProfile,
  });
}

afterEach(() => {
  unregister?.();
  unregister = undefined;
  setProfile.mockClear();
});

describe("switchProfile", () => {
  it("rejects while no profile scope is mounted", async () => {
    await expect(switchProfile("alpha")).rejects.toThrow(/not ready/);
  });

  it("forwards a listed profile to the provider's setter", async () => {
    register();
    await switchProfile("alpha");
    expect(setProfile).toHaveBeenCalledExactlyOnceWith("alpha");
  });

  it("maps the dashboard's own profile to the empty scope", async () => {
    register("alpha");
    await switchProfile("default");
    expect(setProfile).toHaveBeenCalledExactlyOnceWith("");
  });

  it("does nothing for the profile already selected", async () => {
    register("alpha");
    await switchProfile("alpha");
    expect(setProfile).not.toHaveBeenCalled();
  });

  it("rejects anything that is not a listed name", async () => {
    register();
    for (const bad of [
      "ghost",
      "",
      " alpha",
      "ALPHA",
      "/config?profile=alpha",
      "https://evil.example/?profile=alpha",
      42,
      undefined,
    ]) {
      await expect(switchProfile(bad as string)).rejects.toThrow(
        /Unknown profile/,
      );
    }
    expect(setProfile).not.toHaveBeenCalled();
  });
});
