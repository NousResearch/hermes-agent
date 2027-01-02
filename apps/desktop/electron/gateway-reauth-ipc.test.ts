import assert from "node:assert/strict";

import { test } from "vitest";

import { unwrapCloudSignInIpc } from "../../shared/src/cloud-signin-ipc";

import {
  cloudSignInRequiredError,
  isTranscriptRead,
  withCloudSignInSentinel,
} from "./cloud-auth-errors";
import { resolveRemoteOauthTicket } from "./remote-oauth-ticket";

// The renderer's isGatewayReauthRequired (apps/shared/src/websocket-url.ts) reads `needsOauthLogin === true`.
const isGatewayReauthRequired = (error: unknown) =>
  (error as { needsOauthLogin?: unknown })?.needsOauthLogin === true;

// #174323: the ws-ticket mint's 401 (no_cookie) is a gateway re-auth. Electron's invoke keeps only an
// Error's message, so the verdict has to ride main's envelope, exactly as it does for ws-url.
const expired401 = () =>
  resolveRemoteOauthTicket(
    "https://gateway.example.com",
    {},
    {
      hasNativeSession: () => false,
      mintGatewayWsTicket: async () => {
        throw Object.assign(
          new Error('401: {"detail":{"reason":"no_cookie"}}'),
          { statusCode: 401 },
        );
      },
    },
  );

// Electron's invoke rejects with the message alone: a thrown Error's own fields never reach preload.
const viaIpc = async (handler: () => Promise<unknown>) => {
  let envelope;

  try {
    envelope = await withCloudSignInSentinel(handler)();
  } catch (error) {
    throw new Error((error as Error).message);
  }

  return unwrapCloudSignInIpc(envelope);
};

test("a gateway 401 from the ticket mint reaches the renderer as a re-auth, message intact", async () => {
  const main = await expired401().catch((error: Error) => error);

  assert.ok(main instanceof Error);

  const rejected = await viaIpc(expired401).catch((error: unknown) => error);

  assert.equal(isGatewayReauthRequired(rejected), true);
  assert.equal((rejected as { message?: string }).message, main.message);
});

test("on the REST channel single-session and chat-history reads carry the verdict; the rest stay readable Errors", async () => {
  const api = withCloudSignInSentinel(
    async (_request: { method?: string; path: string }) => expired401(),
    { gatewayReauth: isTranscriptRead },
  );

  const history = await api({ path: "/api/sessions/s1/messages?limit=500" });
  assert.equal(history.hermesIpc, "gateway-reauth");

  const metadata = await api({ path: "/api/sessions/s1?profile=default" });
  assert.equal(metadata.hermesIpc, "gateway-reauth");

  await assert.rejects(
    api({ path: "/api/sessions/search?q=hello" }),
    (error) => error instanceof Error && /sign/i.test(error.message),
  );

  await assert.rejects(
    api({ method: "PATCH", path: "/api/sessions/s1" }),
    (error) => error instanceof Error && /sign/i.test(error.message),
  );

  await assert.rejects(
    api({ path: "/api/profiles" }),
    (error) => error instanceof Error && /sign/i.test(error.message),
  );
});

test("other failures keep rejecting as ordinary errors", async () => {
  const rejected = await viaIpc(async () =>
    Promise.reject(new Error("socket hang up")),
  ).catch((error: unknown) => error);

  assert.ok(rejected instanceof Error);
  assert.equal(isGatewayReauthRequired(rejected), false);
  assert.equal(rejected.message, "socket hang up");
});

test("a refused Nous login is still the cloud sign-in rejection, not a gateway re-auth", async () => {
  const rejected = await viaIpc(async () =>
    Promise.reject(
      cloudSignInRequiredError("owl", "insufficient_scope", "Sign in again"),
    ),
  ).catch((error: unknown) => error);

  assert.equal(isGatewayReauthRequired(rejected), false);
  assert.equal((rejected as { name?: string }).name, "CloudSignInRequired");
});
