// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import ChannelsPage from "./ChannelsPage";

const getConfig = vi.hoisted(() => vi.fn());
const saveConfig = vi.hoisted(() => vi.fn());
const getMessagingPlatforms = vi.hoisted(() => vi.fn());
vi.mock("@/lib/api", () => ({ api: { getConfig, saveConfig, getMessagingPlatforms } }));
vi.mock("@/contexts/usePageHeader", () => ({ usePageHeader: () => ({ setEnd: () => undefined }) }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it("offers only supported SMS limits and never enables the channel when saving", async () => {
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const platform = { id: "sms", name: "SMS (Twilio)", state: "disabled", env_vars: [], enabled: false };
  const list = (settings?: string[]) => ({ platforms: [{ ...platform, settings }] });
  getMessagingPlatforms.mockResolvedValueOnce(list()).mockResolvedValue(list(["send_limits"]));
  getConfig.mockResolvedValue({ platforms: { sms: { extra: { send_limits: { enabled: true, monthly_cents: 2510 } } } } });
  saveConfig.mockResolvedValue({ ok: true });
  try {
    await act(async () => { root.render(<ChannelsPage key="old" />); });
    expect(container.textContent).not.toContain("Sending limits");
    await act(async () => { root.render(<ChannelsPage key="new" />); });
    expect(getConfig).not.toHaveBeenCalled();
    await act(async () => { container.querySelector<HTMLButtonElement>('[aria-controls="sms-limits"]')!.click(); });
    expect(container.textContent).toContain("$23.10");
    await act(async () => { container.querySelector<HTMLButtonElement>("#sms-limit-enabled")!.click(); });
    await act(async () => { container.querySelector<HTMLButtonElement>('#sms-limits button[type="submit"]')!.click(); });
    expect(saveConfig).toHaveBeenCalledWith({ platforms: { sms: { extra: { send_limits: { enabled: false } } } } });
    expect(container.textContent).toContain("Saved · Off");
  } finally {
    await act(async () => { root.unmount(); });
    container.remove();
  }
});
