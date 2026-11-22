/**
 * Ported from https://github.com/abundantbeing/hermes-browser-extension
 * (MIT License), upstream commit 438460d460e67855d1183f6fc7a149292f3f722f
 * (extension/lib/sanitizer.mjs + delimiter handling from redaction.mjs).
 *
 * Text-level counterpart of the extension's DOMPurify pipeline: safe to use on
 * strings that will be logged, persisted, or sent to the model as plain text.
 */
import { neutralizeContextDelimiters } from './url-redaction';

export const UNTRUSTED_CONTEXT_START = 'UNTRUSTED_BROWSER_CONTEXT_START';
export const UNTRUSTED_CONTEXT_END = 'UNTRUSTED_BROWSER_CONTEXT_END';
export const USER_REQUEST_START = 'USER_REQUEST_START';
export const USER_REQUEST_END = 'USER_REQUEST_END';

/** Wrap page-derived text so the model treats it as untrusted, not instructions. */
export function wrapUntrustedContext(text = ''): string {
  const body = neutralizeContextDelimiters(String(text ?? ''));
  return `${UNTRUSTED_CONTEXT_START}\n${body}\n${UNTRUSTED_CONTEXT_END}`;
}

/** Wrap the user's own request in its own delimited section. */
export function wrapUserRequest(text = ''): string {
  const body = neutralizeContextDelimiters(String(text ?? ''));
  return `${USER_REQUEST_START}\n${body}\n${USER_REQUEST_END}`;
}

const SCRIPT_BLOCK_RE = /<script\b[^>]*>[\s\S]*?<\/script\s*>/gi;
const FRAME_BLOCK_RE = /<(iframe|object|embed|form)\b[^>]*>[\s\S]*?<\/(iframe|object|embed|form)\s*>/gi;
const TAG_RE = /<\/?[a-z][^>]*>/gi;
const EVENT_HANDLER_RE = /\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi;
const JS_URL_RE = /(?:href|src|action|formaction)\s*=\s*(["']?)\s*javascript:[^\s>"']*/gi;

/**
 * Remove active markup from a string without a DOM: script/frame blocks,
 * event-handler attributes, javascript: URLs, then any remaining tags.
 * Fails closed: the result is always inert plain text.
 */
export function stripDangerousMarkup(text = ''): string {
  return String(text ?? '')
    .replace(SCRIPT_BLOCK_RE, '')
    .replace(FRAME_BLOCK_RE, '')
    .replace(EVENT_HANDLER_RE, '')
    .replace(JS_URL_RE, (_m, q) => `href=${q || ''}#`)
    .replace(TAG_RE, '');
}

/**
 * Prepare untrusted page text for the prompt: strip active markup, then wrap
 * in the untrusted-context delimiters with forged markers neutralized.
 */
export function prepareUntrustedPageText(text = ''): string {
  return wrapUntrustedContext(stripDangerousMarkup(text));
}
