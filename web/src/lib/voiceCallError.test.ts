import { describe, expect, it } from "vitest";

import { voiceCallErrorText } from "@/lib/voiceCallError";

describe("voiceCallErrorText", () => {
  it("shows xAI's own message instead of the raw JSON body", () => {
    const err = new Error(
      'xAI token mint failed: HTTP 400: {"code":"Client specified an invalid argument",'
        + '"error":"Incorrect API key provided. You can obtain an API key from https://console.x.ai."}',
    );
    expect(voiceCallErrorText(err)).toBe(
      "xAI token mint failed: HTTP 400: Incorrect API key provided. You can obtain an API key from https://console.x.ai.",
    );
  });

  it("reads a nested error message and a bare JSON detail", () => {
    expect(voiceCallErrorText('{"error":{"type":"invalid_request_error","message":"Unknown voice."}}')).toBe(
      "Unknown voice.",
    );
    expect(voiceCallErrorText(new Error('HTTP 503: {"detail":"Service temporarily unavailable"}'))).toBe(
      "HTTP 503: Service temporarily unavailable",
    );
  });

  it("leaves text that has no readable JSON body alone", () => {
    const plain = "no xAI credentials (set XAI_API_KEY or `hermes auth add xai`)";
    expect(voiceCallErrorText(new Error(plain))).toBe(plain);
    expect(voiceCallErrorText("unexpected {token}")).toBe("unexpected {token}");
    expect(voiceCallErrorText('HTTP 400: {"code":400}')).toBe('HTTP 400: {"code":400}');
    expect(voiceCallErrorText('xAI token mint failed: HTTP 400: {"error":"Incorrect API key prov')).toBe(
      'xAI token mint failed: HTTP 400: {"error":"Incorrect API key prov',
    );
  });
});
