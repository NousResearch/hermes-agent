import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { OUTPUT_HOLD_MAX_MS, VoiceCallOutputGate } from "@/lib/voiceCallOutputGate";

function fakeSession() {
  return {
    lastResponseHadAudio: true,
    alive: true,
    outputs: [] as [string, string][],
    spoken: [] as string[],
    sendFunctionOutput(callId: string, output: string) {
      this.outputs.push([callId, output]);
    },
    speakAcknowledgment: vi.fn(),
    speakVerbatim(text: string) {
      this.spoken.push(text);
    },
  };
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("VoiceCallOutputGate", () => {
  it("passes a result straight through when nobody is talking", () => {
    const session = fakeSession();
    new VoiceCallOutputGate(session).sendFunctionOutput("c1", "done");
    expect(session.outputs).toEqual([["c1", "done"]]);
  });

  it("holds a result that lands mid-sentence until the reply to that sentence has played", () => {
    const session = fakeSession();
    const gate = new VoiceCallOutputGate(session);

    gate.userSpeechStarted();
    gate.sendFunctionOutput("c1", "The secret word is marmalade.");
    // The barge-in cancels the previous response: quiet again, but the user is still talking.
    gate.status("listening");
    expect(session.outputs).toEqual([]);

    gate.status("speaking");
    expect(session.outputs).toEqual([]);
    gate.status("listening");
    expect(session.outputs).toEqual([["c1", "The secret word is marmalade."]]);
  });

  it("holds a result while the assistant is speaking, through a barge-in", () => {
    const session = fakeSession();
    const gate = new VoiceCallOutputGate(session);

    gate.status("speaking");
    gate.sendFunctionOutput("c1", "answer");
    gate.userSpeechStarted();
    gate.status("listening");
    expect(session.outputs).toEqual([]);

    gate.status("speaking");
    gate.status("listening");
    expect(session.outputs).toEqual([["c1", "answer"]]);
  });

  it("lets a held result go after the hold limit, and the stale turn no longer delays later ones", () => {
    const session = fakeSession();
    const gate = new VoiceCallOutputGate(session);

    gate.userSpeechStarted();
    gate.sendFunctionOutput("c1", "first");
    vi.advanceTimersByTime(OUTPUT_HOLD_MAX_MS - 1);
    expect(session.outputs).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(session.outputs).toEqual([["c1", "first"]]);

    gate.sendFunctionOutput("c2", "second");
    expect(session.outputs).toEqual([["c1", "first"], ["c2", "second"]]);
  });

  it("drops held results and its timer when disposed", () => {
    const session = fakeSession();
    const gate = new VoiceCallOutputGate(session);

    gate.userSpeechStarted();
    gate.sendFunctionOutput("c1", "late");
    gate.dispose();
    vi.advanceTimersByTime(OUTPUT_HOLD_MAX_MS);
    gate.status("listening");
    expect(session.outputs).toEqual([]);
  });

  it("forwards everything else to the session", () => {
    const session = fakeSession();
    const gate = new VoiceCallOutputGate(session);

    gate.speakAcknowledgment();
    gate.speakVerbatim?.("Running terminal.");
    session.lastResponseHadAudio = false;
    session.alive = false;

    expect(session.speakAcknowledgment).toHaveBeenCalledOnce();
    expect(session.spoken).toEqual(["Running terminal."]);
    expect(gate.lastResponseHadAudio).toBe(false);
    expect(gate.alive).toBe(false);
  });
});
