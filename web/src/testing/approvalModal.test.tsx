import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { PendingApproval } from "@/api/types";
import { ApprovalModal } from "@/components/ApprovalModal";
import { expectNoA11yViolations } from "./setup";

const SAMPLE_APPROVAL: PendingApproval = {
  callId: "call-99",
  sessionId: "sess-1",
  tool: "terminal",
  commandPreview: "git clean -fdx /workspace/tmp",
  risk: "high",
  reason: "Destructive filesystem operation requires confirmation.",
};

describe("ApprovalModal", () => {
  it("supports Approve Once, Approve Session, Deny, and passes a11y checks", async () => {
    const onRespond = vi.fn();
    const { container } = render(<ApprovalModal onRespond={onRespond} request={SAMPLE_APPROVAL} />);

    expect(screen.getByRole("alertdialog")).toBeInTheDocument();
    expect(screen.getByText("Tool Approval Required")).toBeInTheDocument();
    expect(screen.getByText("git clean -fdx /workspace/tmp")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Approve Once/i }));
    expect(onRespond).toHaveBeenLastCalledWith("call-99", "approve_once");

    fireEvent.click(screen.getByRole("button", { name: /Approve Session/i }));
    expect(onRespond).toHaveBeenLastCalledWith("call-99", "approve_session");

    fireEvent.click(screen.getByRole("button", { name: /Deny \(Esc\)/i }));
    expect(onRespond).toHaveBeenLastCalledWith("call-99", "deny");

    await expectNoA11yViolations(container);
  });

  it("fails closed with Escape-to-Deny when Escape is pressed", () => {
    const onRespond = vi.fn();
    render(<ApprovalModal onRespond={onRespond} request={SAMPLE_APPROVAL} />);

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onRespond).toHaveBeenCalledTimes(1);
    expect(onRespond).toHaveBeenCalledWith("call-99", "deny");
  });
});
