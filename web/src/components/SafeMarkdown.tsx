import type React from "react";

interface KeyedLine {
  id: string;
  text: string;
}

type SafeBlock =
  | { id: string; kind: "code"; language: string; text: string }
  | { id: string; kind: "heading"; level: number; text: string }
  | { id: string; kind: "list"; ordered: boolean; items: KeyedLine[] }
  | { id: string; kind: "blockquote"; lines: KeyedLine[] }
  | { id: string; kind: "paragraph"; text: string };

export interface SafeMarkdownProps {
  className?: string;
  text: string;
}

const SAFE_LINK_RE = /^\[([^\]]+)\]\(((?:https?:\/\/|mailto:|#)[^)\s]+)\)$/;

export function isSafeHref(href: string): boolean {
  const trimmed = href.trim();
  return (
    trimmed.startsWith("https://") ||
    trimmed.startsWith("http://") ||
    trimmed.startsWith("mailto:") ||
    trimmed.startsWith("#")
  );
}

/**
 * Pure-React markdown renderer with zero raw HTML injection.
 * Untrusted strings, script tags, and disallowed URL schemes remain plain text.
 */
export function parseSafeMarkdown(raw: string): SafeBlock[] {
  const normalized = raw.replace(/\r\n/g, "\n");
  const blocks: SafeBlock[] = [];
  let paragraphLines: string[] = [];
  let listItems: KeyedLine[] = [];
  let listOrdered = false;
  let quoteLines: KeyedLine[] = [];
  let codeLines: string[] = [];
  let codeLanguage: string | null = null;
  let seq = 0;

  const nextId = (prefix: string): string => `${prefix}-${seq++}`;

  const flushParagraph = (): void => {
    if (paragraphLines.length > 0) {
      blocks.push({
        id: nextId("p"),
        kind: "paragraph",
        text: paragraphLines.join("\n").trim(),
      });
      paragraphLines = [];
    }
  };

  const flushList = (): void => {
    if (listItems.length > 0) {
      blocks.push({
        id: nextId("list"),
        kind: "list",
        ordered: listOrdered,
        items: listItems,
      });
      listItems = [];
    }
  };

  const flushQuote = (): void => {
    if (quoteLines.length > 0) {
      blocks.push({
        id: nextId("quote"),
        kind: "blockquote",
        lines: quoteLines,
      });
      quoteLines = [];
    }
  };

  const flushCode = (): void => {
    blocks.push({
      id: nextId("code"),
      kind: "code",
      language: codeLanguage ?? "",
      text: codeLines.join("\n"),
    });
    codeLines = [];
    codeLanguage = null;
  };

  for (const line of normalized.split("\n")) {
    const fence = line.match(/^```([A-Za-z0-9_+-]*)\s*$/);
    if (fence) {
      if (codeLanguage !== null) {
        flushCode();
      } else {
        flushParagraph();
        flushList();
        flushQuote();
        codeLanguage = fence[1] ?? "";
      }
      continue;
    }

    if (codeLanguage !== null) {
      codeLines.push(line);
      continue;
    }

    if (!line.trim()) {
      flushParagraph();
      flushList();
      flushQuote();
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      flushParagraph();
      flushList();
      flushQuote();
      blocks.push({
        id: nextId("h"),
        kind: "heading",
        level: headingMatch[1]?.length ?? 3,
        text: (headingMatch[2] ?? "").trim(),
      });
      continue;
    }

    const quoteMatch = line.match(/^>\s?(.*)$/);
    if (quoteMatch) {
      flushParagraph();
      flushList();
      quoteLines.push({ id: nextId("ql"), text: quoteMatch[1] ?? "" });
      continue;
    }

    const unorderedMatch = line.match(/^\s*[-*]\s+(.+)$/);
    if (unorderedMatch) {
      flushParagraph();
      flushQuote();
      if (listItems.length > 0 && listOrdered) {
        flushList();
      }
      listOrdered = false;
      listItems.push({ id: nextId("li"), text: (unorderedMatch[1] ?? "").trim() });
      continue;
    }

    const orderedMatch = line.match(/^\s*\d+\.\s+(.+)$/);
    if (orderedMatch) {
      flushParagraph();
      flushQuote();
      if (listItems.length > 0 && !listOrdered) {
        flushList();
      }
      listOrdered = true;
      listItems.push({ id: nextId("li"), text: (orderedMatch[1] ?? "").trim() });
      continue;
    }

    flushList();
    flushQuote();
    paragraphLines.push(line);
  }

  if (codeLanguage !== null) {
    flushCode();
  }
  flushParagraph();
  flushList();
  flushQuote();

  return blocks;
}

function renderInline(text: string, prefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const codeSegments = text.split(/(`[^`]+`)/g);
  let tokenIdx = 0;

  for (const segment of codeSegments) {
    if (!segment) {
      continue;
    }
    if (segment.startsWith("`") && segment.endsWith("`") && segment.length >= 2) {
      nodes.push(
        <code
          className="rounded bg-inset px-1.5 py-0.5 text-[0.85em] text-accent-text"
          key={`${prefix}-ic-${tokenIdx++}`}
        >
          {segment.slice(1, -1)}
        </code>,
      );
      continue;
    }

    const linkSegments = segment.split(/(\[[^\]]+\]\([^)\s]+\))/g);
    for (const part of linkSegments) {
      if (!part) {
        continue;
      }
      const linkMatch = part.match(SAFE_LINK_RE);
      if (linkMatch) {
        const label = linkMatch[1] ?? "";
        const href = linkMatch[2] ?? "#";
        if (isSafeHref(href)) {
          nodes.push(
            <a
              className="font-medium text-accent-text underline decoration-accent-border underline-offset-2 hover:text-content"
              href={href}
              key={`${prefix}-lnk-${tokenIdx++}`}
              rel="noopener noreferrer"
              target={href.startsWith("#") ? undefined : "_blank"}
            >
              {label}
            </a>,
          );
          continue;
        }
      }

      const boldSegments = part.split(/(\*\*[^*]+\*\*)/g);
      for (const boldPart of boldSegments) {
        if (!boldPart) {
          continue;
        }
        if (boldPart.startsWith("**") && boldPart.endsWith("**") && boldPart.length > 4) {
          nodes.push(
            <strong className="font-semibold text-content" key={`${prefix}-b-${tokenIdx++}`}>
              {boldPart.slice(2, -2)}
            </strong>,
          );
        } else {
          nodes.push(boldPart);
        }
      }
    }
  }

  return nodes;
}

export function SafeMarkdown({ className, text }: SafeMarkdownProps): React.JSX.Element {
  const blocks = parseSafeMarkdown(text);
  if (blocks.length === 0) {
    return <div className={className} />;
  }

  return (
    <div className={["space-y-2.5 text-sm leading-relaxed", className].filter(Boolean).join(" ")}>
      {blocks.map((block) => {
        if (block.kind === "code") {
          return (
            <div className="hermes-code-block" key={block.id}>
              {block.language ? (
                <div className="border-b border-line-subtle px-3 py-1 text-[11px] font-medium uppercase tracking-wider text-content-muted">
                  {block.language}
                </div>
              ) : null}
              <pre className="m-0 overflow-x-auto p-3 text-xs leading-5 text-content">
                <code>{block.text}</code>
              </pre>
            </div>
          );
        }

        if (block.kind === "heading") {
          const Tag = block.level <= 2 ? "h3" : "h4";
          return (
            <Tag
              className={
                block.level <= 2
                  ? "text-base font-semibold text-content"
                  : "text-sm font-semibold text-content"
              }
              key={block.id}
            >
              {renderInline(block.text, block.id)}
            </Tag>
          );
        }

        if (block.kind === "blockquote") {
          return (
            <blockquote
              className="border-l-2 border-accent pl-3 text-content-secondary italic"
              key={block.id}
            >
              {block.lines.map((line) => (
                <p className="m-0" key={line.id}>
                  {renderInline(line.text, line.id)}
                </p>
              ))}
            </blockquote>
          );
        }

        if (block.kind === "list") {
          const ListTag = block.ordered ? "ol" : "ul";
          return (
            <ListTag
              className={
                block.ordered
                  ? "list-decimal space-y-1 pl-5 text-content-secondary"
                  : "list-disc space-y-1 pl-5 text-content-secondary"
              }
              key={block.id}
            >
              {block.items.map((item) => (
                <li key={item.id}>{renderInline(item.text, item.id)}</li>
              ))}
            </ListTag>
          );
        }

        return (
          <p className="m-0 whitespace-pre-wrap break-words text-content-secondary" key={block.id}>
            {renderInline(block.text, block.id)}
          </p>
        );
      })}
    </div>
  );
}
