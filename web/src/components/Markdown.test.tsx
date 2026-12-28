import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import { Markdown } from "./Markdown";

const hrefs = (content: string) =>
  [...renderToStaticMarkup(<Markdown content={content} />).matchAll(/href="([^"]*)"/g)].map((m) => m[1]);

it("ends a bare link at full-width punctuation and keeps letters of any script", () => {
  expect(hrefs("见 https://github.com/o/r/pull/12。请看下一个")).toEqual(["https://github.com/o/r/pull/12"]);
  expect(hrefs("https://a.com/x、https://b.com/y！")).toEqual(["https://a.com/x", "https://b.com/y"]);
  expect(hrefs("https://zh.wikipedia.org/wiki/人工智能，还有 https://例え.jp/案内")).toEqual([
    "https://zh.wikipedia.org/wiki/人工智能",
    "https://例え.jp/案内",
  ]);
  expect(hrefs("https://example.com/wiki/O’Brien")).toEqual(["https://example.com/wiki/O’Brien"]);
});
