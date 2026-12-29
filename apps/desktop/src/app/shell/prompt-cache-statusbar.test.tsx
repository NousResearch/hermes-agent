import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/i18n", () => ({
  useI18n: () => ({
    t: {
      shell: {
        statusbar: {
          promptCache: {
            cold: "Cache cold",
            coldTitle: "Prompt cache is cold",
            live: "Cache live",
            liveTitle: (until: string) => `Prompt cache is live until ${until}`,
            retentionKnown: (retention: string, readTokens?: number) =>
              `${retention} retention reported${readTokens == null ? "" : ` · last cache read: ${readTokens.toLocaleString()} tokens`}`,
            retentionUnknown: (retention: string, readTokens?: number) =>
              `${retention} retention reported; expiry unknown${readTokens == null ? "" : ` · last cache read: ${readTokens.toLocaleString()} tokens`}`,
            toggle: "Prompt cache",
            unknown: "Cache",
            unknownTitle: "This route does not say how long its prompt cache lasts",
          },
        },
      },
    },
  }),
}));

vi.mock("@/lib/statusbar", () => ({
  promptCacheUntilLabel: (until: number) => `until:${until}`,
  usePromptCacheState: () => ({ live: undefined, timeLeft: undefined }),
}));

import { usePromptCacheStatusbarItem } from "./prompt-cache-statusbar";

describe("prompt-cache statusbar retention", () => {
  it("shows the reported policy and last read when the expiry is unknown", () => {
    const { result } = renderHook(() =>
      usePromptCacheStatusbarItem(undefined, undefined, "24h", 4480),
    );

    expect(result.current.hidden).toBe(false);
    expect(result.current.label).toBe("Cache");
    expect(result.current.title).toBe(
      "24h retention reported; expiry unknown · last cache read: 4,480 tokens",
    );
  });
});
