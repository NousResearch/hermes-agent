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
    expect(screen.getByTestId("approval-session-id")).toHaveTextContent("sess-1");
    expect(screen.getByText("git clean -fdx /workspace/tmp")).toBeInTheDocument();
    expect(screen.queryByTestId("approval-queue-count")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Approve Once/i }));
    expect(onRespond).toHaveBeenLastCalledWith("call-99", "approve_once");

    fireEvent.click(screen.getByRole("button", { name: /Approve Session/i }));
    expect(onRespond).toHaveBeenLastCalledWith("call-99", "approve_session");

    fireEvent.click(screen.getByRole("button", { name: /Deny \(Esc\)/i }));
    expect(onRespond).toHaveBeenLastCalledWith("call-99", "deny");

    await expectNoA11yViolations(container);
  });

  it("traps keyboard focus, avoids refocusing on parent updates, and restores trigger focus", () => {
    const trigger = document.createElement("button");
    trigger.textContent = "Open approval";
    document.body.appendChild(trigger);
    try {
      trigger.focus();
      const onRespond = vi.fn();
      const { rerender } = render(
        <ApprovalModal onRespond={onRespond} request={SAMPLE_APPROVAL} />,
      );

      const deny = screen.getByRole("button", { name: /Deny \(Esc\)/i });
      const approveOnce = screen.getByRole("button", { name: /Approve Once/i });
      expect(deny).toHaveFocus();

      fireEvent.keyDown(window, { key: "Tab", shiftKey: true });
      expect(approveOnce).toHaveFocus();

      rerender(<ApprovalModal onRespond={vi.fn()} request={SAMPLE_APPROVAL} />);
      expect(approveOnce).toHaveFocus();

      fireEvent.keyDown(window, { key: "Tab" });
      expect(deny).toHaveFocus();

      rerender(<ApprovalModal onRespond={onRespond} request={null} />);
      expect(trigger).toHaveFocus();
    } finally {
      trigger.remove();
    }
  });

  it("fails closed with Escape-to-Deny when Escape is pressed", () => {
    const onRespond = vi.fn();
    render(<ApprovalModal onRespond={onRespond} request={SAMPLE_APPROVAL} />);

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onRespond).toHaveBeenCalledTimes(1);
    expect(onRespond).toHaveBeenCalledWith("call-99", "deny");
  });

  it("displays queue count badge when multiple approvals are pending", () => {
    render(<ApprovalModal onRespond={vi.fn()} pendingCount={3} request={SAMPLE_APPROVAL} />);
    expect(screen.getByTestId("approval-session-id")).toHaveTextContent("sess-1");
    expect(screen.getByTestId("approval-queue-count")).toHaveTextContent("1 of 3");
  });
});
