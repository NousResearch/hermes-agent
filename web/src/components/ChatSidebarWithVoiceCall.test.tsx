// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";

const seen = vi.hoisted(() => ({
  sidebar: [] as Record<string, unknown>[],
  voice: [] as Record<string, unknown>[],
}));

vi.mock("@/components/ChatSidebar", () => ({
  ChatSidebar: (props: Record<string, unknown>) => {
    seen.sidebar.push(props);
    return <div data-part="model-box" />;
  },
}));
vi.mock("@/components/VoiceCallCard", () => ({
  VoiceCallCard: (props: Record<string, unknown>) => {
    seen.voice.push(props);
    return <div data-part="voice-call" />;
  },
}));

let container: HTMLDivElement;
let root: Root;

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
});

describe("ChatSidebarWithVoiceCall", () => {
  it("puts the voice call card above the model box under the same profile", async () => {
    const { ChatSidebarWithVoiceCall } = await import("./ChatSidebarWithVoiceCall");
    const props = {
      channel: "chan-1",
      onDashboardNewSessionRequest: vi.fn(),
      onSessionTitleChange: vi.fn(),
      profile: "coder",
    };
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    await act(async () => root.render(<ChatSidebarWithVoiceCall {...props} />));

    const parts = [...container.querySelectorAll("[data-part]")].map((el) => el.getAttribute("data-part"));
    expect(parts).toEqual(["voice-call", "model-box"]);
    expect(seen.voice.at(-1)).toEqual({ profile: "coder" });
    expect(seen.sidebar.at(-1)).toEqual(props);
  });
});
