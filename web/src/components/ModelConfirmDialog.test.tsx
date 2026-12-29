// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import { ModelConfirmDialog } from "./ModelConfirmDialog";

it("keeps the profile's data-policy title and falls back for a legacy gateway", () => {
  const root = createRoot(document.createElement("div"));
  const props = { loading: false, onCancel: vi.fn(), onConfirm: vi.fn() };
  const confirmation = {
    confirm_required: true,
    confirm_title: "此套餐会将你的数据用于训练",
    confirm_message: "请勿用于机密数据。",
  };
  try {
    act(() => root.render(<ModelConfirmDialog {...props} confirmation={confirmation} />));
    expect(document.querySelector('[role="dialog"] h2')?.textContent).toBe(confirmation.confirm_title);
    expect(document.querySelector('[role="dialog"] p')?.textContent).toBe(confirmation.confirm_message);

    act(() => root.render(<ModelConfirmDialog {...props} confirmation={{ warning: "Legacy warning" }} />));
    expect(document.querySelector('[role="dialog"] h2')?.textContent).toBe("Model Selection Warning");
    expect(document.querySelector('[role="dialog"] p')?.textContent).toBe("Legacy warning");
  } finally {
    act(() => root.unmount());
  }
});
