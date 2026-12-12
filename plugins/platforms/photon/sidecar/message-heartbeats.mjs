import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";

const MESSAGE_RPC = "/photon.imessage.v1.MessageService/SubscribeMessageEvents";

function pinnedPackage(entry, manifest, version) {
  const pkg = JSON.parse(readFileSync(resolve(dirname(entry), manifest), "utf8"));
  if (pkg.version !== version) {
    throw new Error(`expected ${pkg.name} ${version}`);
  }
  return createRequire(entry);
}

// Advanced iMessage 2.2.0 hides the generated client behind a lazy proxy and
// drops heartbeats in MessagesResource.subscribeEvents. Its nice-grpc 2.1.17
// factory looks up this writable CommonJS export when it builds RPC methods
// (lib/client/ClientFactory.js). Wrap only the exact messages RPC at that seam,
// before Spectrum creates clients. This leaves the SDK files and decoder alone.
function streamingFactory() {
  const require = createRequire(import.meta.url);
  const spectrum = require.resolve("spectrum-ts");
  pinnedPackage(spectrum, "../package.json", "12.10.1");
  const providerEntry = require.resolve("spectrum-ts/providers/imessage");
  const provider = createRequire(providerEntry).resolve("@spectrum-ts/imessage");
  const providerRequire = pinnedPackage(provider, "../package.json", "12.10.1");
  const advanced = providerRequire.resolve("@photon-ai/advanced-imessage/grpc");
  const advancedRequire = pinnedPackage(advanced, "../package.json", "2.2.0");
  const niceGrpc = advancedRequire.resolve("nice-grpc");
  const niceRequire = pinnedPackage(niceGrpc, "../package.json", "2.1.17");
  return niceRequire("./client/createServerStreamingMethod.js");
}

export function enableMessageHeartbeats() {
  const factory = streamingFactory();
  const descriptor = Object.getOwnPropertyDescriptor(factory, "createServerStreamingMethod");
  if (!descriptor?.writable || typeof descriptor.value !== "function") {
    throw new Error("SDK server-streaming factory is not wrappable");
  }
  const original = descriptor.value;
  const subscriptions = new Set();
  let heartbeatCount = 0;
  let lastHeartbeatAt = null;

  // The body starts on the first next(), not at subscribe time, and only
  // counts time spent waiting on a frame (not downstream backpressure).
  async function* observe(frames, signal) {
    const subscription = { waitingSince: performance.now() };
    const remove = () => subscriptions.delete(subscription);
    if (!signal?.aborted) {
      subscriptions.add(subscription);
      signal?.addEventListener("abort", remove, { once: true });
    }
    try {
      for await (const frame of frames) {
        subscription.waitingSince = null;
        if (!signal?.aborted && frame.heartbeat) {
          lastHeartbeatAt = new Date(Date.now()).toISOString();
          heartbeatCount += 1;
        }
        yield frame;
        subscription.waitingSince = performance.now();
      }
    } finally {
      signal?.removeEventListener("abort", remove);
      remove();
    }
  }

  factory.createServerStreamingMethod = function (definition, ...args) {
    const method = original.call(this, definition, ...args);
    if (definition.path !== MESSAGE_RPC) return method;
    return function (request, options) {
      return observe(method.call(this, request, options), options?.signal);
    };
  };

  return {
    snapshot: () => ({ heartbeatCount, lastHeartbeatAt, activeMessageSubscriptions: subscriptions.size }),
    longestWaitMs() {
      const now = performance.now();
      let longest = 0;
      for (const { waitingSince } of subscriptions) {
        if (waitingSince !== null) longest = Math.max(longest, now - waitingSince);
      }
      return longest;
    },
  };
}
