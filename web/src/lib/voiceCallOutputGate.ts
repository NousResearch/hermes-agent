import type { RealtimeVoiceStatus, VoiceSession } from "@hermes/shared";

/** The longest a tool result waits for a quiet moment before it goes out anyway. */
export const OUTPUT_HOLD_MAX_MS = 15_000;

/**
 * The voice card's session for the supervisor controller: tool results wait
 * until nobody is talking. A consult answer delivered while the user is
 * mid-sentence (or the assistant is still speaking) gets its spoken follow-up
 * cancelled by the server's barge-in and is never heard, so it is held until
 * the assistant has answered the user and gone quiet.
 */
export class VoiceCallOutputGate implements VoiceSession {
  readonly speakVerbatim?: (text: string, interruptible?: boolean) => void;
  private readonly session: VoiceSession;
  private readonly held: [string, string][] = [];
  private userTalking = false;
  private userAnswered = false;
  private assistantSpeaking = false;
  private holdTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(session: VoiceSession) {
    this.session = session;
    this.speakVerbatim = session.speakVerbatim?.bind(session);
  }

  get lastResponseHadAudio(): boolean {
    return this.session.lastResponseHadAudio;
  }

  get alive(): boolean | undefined {
    return this.session.alive;
  }

  speakAcknowledgment(): void {
    this.session.speakAcknowledgment();
  }

  sendFunctionOutput(callId: string, output: string): void {
    this.held.push([callId, output]);
    this.holdTimer ??= setTimeout(() => {
      this.userTalking = false;
      this.deliver();
    }, OUTPUT_HOLD_MAX_MS);
    this.deliverIfQuiet();
  }

  userSpeechStarted(): void {
    this.userTalking = true;
    this.userAnswered = false;
  }

  status(status: RealtimeVoiceStatus): void {
    if (status === "speaking") {
      this.assistantSpeaking = true;
      this.userAnswered = this.userTalking;
    } else if (status === "listening") {
      this.assistantSpeaking = false;
      this.userTalking &&= !this.userAnswered;
      this.deliverIfQuiet();
    }
  }

  dispose(): void {
    this.held.length = 0;
    this.clearHoldTimer();
  }

  private deliverIfQuiet(): void {
    if (!this.userTalking && !this.assistantSpeaking) {
      this.deliver();
    }
  }

  private deliver(): void {
    this.clearHoldTimer();
    for (const [callId, output] of this.held.splice(0)) {
      this.session.sendFunctionOutput(callId, output);
    }
  }

  private clearHoldTimer(): void {
    if (this.holdTimer !== null) {
      clearTimeout(this.holdTimer);
      this.holdTimer = null;
    }
  }
}
