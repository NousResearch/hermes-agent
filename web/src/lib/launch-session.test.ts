// @vitest-environment jsdom
import { afterEach, describe, expect, it } from "vitest";

import { adoptLaunchSession, dropLaunchSession } from "./launch-session";

const key = (basePath: string) =>
  `hermes.webapp.session.v1:${JSON.stringify([window.location.origin, basePath])}`;

afterEach(() => {
  window.sessionStorage.clear();
  delete window.__HERMES_SESSION_TOKEN__;
});

describe("launch-session", () => {
  it("leaves a tab without a launch-link credential signed out", () => {
    expect(adoptLaunchSession("")).toBe(false);
    expect(window.__HERMES_SESSION_TOKEN__).toBeUndefined();
  });

  it("adopts the credential the launch page left for this origin and base path", () => {
    window.sessionStorage.setItem(key("/hermes"), "launch-token");
    expect(adoptLaunchSession("")).toBe(false);
    expect(adoptLaunchSession("/hermes")).toBe(true);
    expect(window.__HERMES_SESSION_TOKEN__).toBe("launch-token");
  });

  it("forgets a refused credential so the next load asks for a new link", () => {
    window.sessionStorage.setItem(key(""), "stale");
    dropLaunchSession("");
    expect(adoptLaunchSession("")).toBe(false);
  });
});
