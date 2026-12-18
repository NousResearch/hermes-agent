import { beforeEach, describe, expect, it, vi } from "vitest";

import { createGatewayEventHandler } from "../app/createGatewayEventHandler.js";
import { createServerRequestHandler } from "../app/createServerRequestHandler.js";
import { getOverlayState, resetOverlayState } from "../app/overlayStore.js";
import { resetServerRequestsForTests } from "../app/serverRequestStore.js";
import { turnController } from "../app/turnController.js";
import { resetTurnState } from "../app/turnStore.js";
import { patchUiState, resetUiState } from "../app/uiStore.js";
import { approvalOptions } from "../components/prompts.js";

// Split out of createGatewayEventHandler.test.ts (file-size budget): the
// "Allow in this project" approval choice on the native TUI card. The request
// helper, ctx builder and beforeEach are copies of the ones there.
const serverRequest = (
  method: string,
  params: Record<string, unknown>,
  id = `srq-${method}`,
) => {
  const respond = vi.fn();

  const handled = createServerRequestHandler({
    ringPromptBell: vi.fn(),
    setStatus: (status) => patchUiState({ status }),
  })({
    fail: vi.fn(),
    id,
    method,
    params,
    respond,
  });

  return { handled, respond };
};

const ref = <T>(current: T) => ({ current });

const buildCtx = () =>
  ({
    composer: {
      dequeue: () => undefined,
      queueEditRef: ref<null | number>(null),
      sendQueued: vi.fn(),
      setInput: vi.fn(),
    },
    gateway: {
      gw: { request: vi.fn(async () => null) },
      rpc: vi.fn(async () => null),
    },
    session: {
      STARTUP_RESUME_ID: "",
      colsRef: ref(80),
      newSession: vi.fn(),
      resetSession: vi.fn(),
      resumeById: vi.fn(),
      setCatalog: vi.fn(),
    },
    submission: { submitRef: { current: vi.fn() } },
    system: { bellOnComplete: false, sys: vi.fn() },
    transcript: {
      appendMessage: vi.fn(),
      panel: vi.fn(),
      setHistoryItems: vi.fn(),
    },
    voice: {
      setProcessing: vi.fn(),
      setRecording: vi.fn(),
      setVoiceEnabled: vi.fn(),
    },
  }) as any;

describe("createGatewayEventHandler approval project choice", () => {
  beforeEach(() => {
    resetOverlayState();
    resetUiState();
    resetTurnState();
    resetServerRequestsForTests();
    turnController.fullReset();
  });

  it("carries the offered project folder onto the overlay, live or re-delivered on resume", () => {
    serverRequest("approval", {
      allow_project: true,
      choices: ["once", "session", "project", "always", "deny"],
      command: "rm -rf build",
      description: "recursive delete",
      project_root: "/srv/repo",
    });

    expect(getOverlayState().approval).toMatchObject({
      choices: ["once", "session", "project", "always", "deny"],
      projectRoot: "/srv/repo",
    });
  });

  it("carries the offered project folder from a canonical approval.request, and offers no project without it", () => {
    const onEvent = createGatewayEventHandler(buildCtx());
    const choices = ["once", "session", "project", "always", "deny"];
    const event = (extra: object) =>
      ({
        payload: {
          choices,
          command: "x",
          description: "d",
          execution_generation: 2,
          prompt_id: "p-1",
          ...extra,
        },
        session_id: "sid-c",
        type: "approval.request",
      }) as any;

    onEvent(event({ project_root: "/srv/repo" }));
    expect(approvalOptions(getOverlayState().approval!)).toEqual([
      "once",
      "session",
      "project",
      "always",
      "deny",
    ]);
    expect(getOverlayState().approval?.projectRoot).toBe("/srv/repo");

    onEvent(event({}));
    expect(approvalOptions(getOverlayState().approval!)).toEqual([
      "once",
      "session",
      "always",
      "deny",
    ]);
  });
});
