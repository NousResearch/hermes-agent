import http from "node:http";
import https from "node:https";

/**
 * Upper bound on an image fetched from a remote URL in the desktop main process.
 * A chat image is normally a few hundred kilobytes; 32 MiB leaves room for large
 * screenshots and generated images without letting a URL exhaust main-process memory.
 */
export const IMAGE_FETCH_MAX_BYTES = 32 * 1024 * 1024;

/** How long the main process waits for headers and the full body. */
export const IMAGE_FETCH_TIMEOUT_MS = 30_000;

export interface ImageFetchOptions {
  maxBytes?: number;
  timeoutMs?: number;
}

export interface FetchedImage {
  buffer: Buffer;
  mimeType: string;
}

/**
 * Fetch an http(s) image with a hard byte cap and a timeout.
 *
 * The desktop renderer can ask the main process to save an image from a message.
 * The URL is page-controlled, so this path must not buffer an unbounded body or
 * wait forever. Content-Length is checked before the body is read when present;
 * the streaming counter covers chunked responses and lying headers.
 */
export function fetchImageUrl(
  rawUrl: string,
  options: ImageFetchOptions = {},
): Promise<FetchedImage> {
  const maxBytes = options.maxBytes ?? IMAGE_FETCH_MAX_BYTES;
  const timeoutMs = options.timeoutMs ?? IMAGE_FETCH_TIMEOUT_MS;

  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return Promise.reject(new Error("Invalid image URL: " + rawUrl));
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return Promise.reject(
      new Error("Unsupported image URL scheme: " + parsed.protocol),
    );
  }

  const client = parsed.protocol === "https:" ? https : http;

  return new Promise((resolve, reject) => {
    let settled = false;
    const fail = (error: Error) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(deadline);
      reject(error);
    };

    const req = client.get(parsed, (res) => {
      const status = res.statusCode || 500;
      if (status >= 400) {
        fail(new Error("Failed to fetch " + rawUrl + ": " + status));
        req.destroy();
        return;
      }

      const declared = Number(res.headers["content-length"] || 0);
      if (Number.isFinite(declared) && declared > maxBytes) {
        fail(new Error("Image is larger than " + maxBytes + " bytes"));
        req.destroy();
        return;
      }

      const chunks: Buffer[] = [];
      let total = 0;
      res.on("error", fail);
      res.on("data", (chunk: Buffer) => {
        total += chunk.length;
        if (total > maxBytes) {
          fail(new Error("Image is larger than " + maxBytes + " bytes"));
          res.destroy();
          req.destroy();
          return;
        }
        chunks.push(chunk);
      });
      res.on("end", () => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(deadline);
        resolve({
          buffer: Buffer.concat(chunks),
          mimeType: String(
            res.headers["content-type"] || "application/octet-stream",
          ),
        });
      });
    });

    // Socket inactivity resets with every chunk. Bound the entire transfer.
    const deadline = setTimeout(() => {
      fail(new Error("Image fetch timed out after " + timeoutMs + "ms"));
      req.destroy();
    }, timeoutMs);
    req.on("error", fail);
  });
}
