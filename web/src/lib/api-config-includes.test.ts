// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { api } from "./api";

afterEach(() => vi.unstubAllGlobals());

it.each([false, true])("preserves the form's include mode (%s) and management profile", async (using) => {
  const config = { display: { language: "it" } };
  const request = vi.fn().mockResolvedValueOnce(Response.json({ config, using_includes: using }))
    .mockResolvedValueOnce(Response.json({ ok: true }))
    .mockResolvedValueOnce(Response.json({ ok: true }));
  vi.stubGlobal("fetch", request);
  const edit = await api.getConfigForEdit("work");
  await api.saveConfig(edit.config, "work", edit.using_includes);
  await api.saveConfig({ agent: { max_turns: 47 } }, "work");
  const params = (n: number) => new URL(request.mock.calls[n][0], "https://example.invalid").searchParams;
  expect(params(0).get("for_edit")).toBe("true");
  expect(params(0).get("profile")).toBe("work");
  expect(params(1).get("expect_includes")).toBe(String(using));
  expect(params(1).get("profile")).toBe("work");
  expect(JSON.parse(request.mock.calls[1][1].body)).toEqual({ config });
  expect(params(2).has("expect_includes")).toBe(false);
});
