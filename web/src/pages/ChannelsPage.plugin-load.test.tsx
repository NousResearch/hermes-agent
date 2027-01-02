// @vitest-environment jsdom
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import type { MessagingPlatform } from "@/lib/api";
import { PlatformError } from "./ChannelsPage";

const text = (card: Partial<MessagingPlatform>) =>
  renderToStaticMarkup(<PlatformError platform={card as MessagingPlatform} />);

it("a plugin that did not load shows the dashboard's own sentence, other errors the gateway's", () => {
  const failed = { error_code: "plugin_load_failed", error_message: "from the server" };
  expect(text({ ...failed, missing_module: "inkbox_sdk" })).toMatch(/Python package inkbox_sdk/);
  expect(text(failed)).toMatch(/gateway log/);
  expect(text(failed) + text({ ...failed, missing_module: "x" })).not.toMatch(/from the server/);
  expect(text({ error_code: "auth", error_message: "Bad token" })).toMatch(/Bad token/);
  expect(text({ error_code: null, error_message: null })).toBe("");
});
