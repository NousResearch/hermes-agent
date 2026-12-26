// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import { useSoulEditor } from "./ProfilesPage_soulState";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it("an older read of the same profile that fails late leaves the open draft alone", async () => {
  let failOlder!: (err: Error) => void;
  vi.spyOn(api, "getProfileSoul")
    .mockReturnValueOnce(new Promise((_, reject) => (failOlder = reject)))
    .mockResolvedValueOnce({ content: "persona", exists: true });
  const showToast = vi.fn();
  let editor!: ReturnType<typeof useSoulEditor>;
  function Probe() {
    editor = useSoulEditor(showToast, () => undefined);
    return null;
  }
  const root = createRoot(document.createElement("div"));
  await act(async () => root.render(<Probe />));

  // Open, close while the read is pending, open again.
  await act(async () => void editor.load("scout"));
  act(() => editor.forget());
  await act(async () => editor.load("scout"));
  act(() => editor.setText("persona, edited"));
  await act(async () => failOlder(new Error("late")));

  // An error here would put a Retry over the draft, and Retry clears it.
  expect(editor).toMatchObject({ text: "persona, edited", unread: false, readError: null });
  expect(showToast).not.toHaveBeenCalled();
  act(() => root.unmount());
});
