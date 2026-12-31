'use client'

import { type TextMessagePartProps, TextMessagePartProvider, useMessagePartText } from '@assistant-ui/react'
import {
  type StreamdownTextComponents,
  StreamdownTextPrimitive,
  type SyntaxHighlighterProps,
  tailBoundedRemend
} from '@assistant-ui/react-streamdown'
import {
  Children,
  type ComponentProps,
  createContext,
  isValidElement,
  memo,
  type ReactNode,
  useContext,
  useDeferredValue,
  useMemo
} from 'react'
import { defaultRemarkPlugins, useIsCodeFenceIncomplete } from 'streamdown'

import { useTranscriptOwner } from '@/app/chat/use-transcript-owner'
import { ExpandableBlock } from '@/components/chat/expandable-block'
import {
  MediaPlaybackAttachment,
  OpenMediaAttachmentLink,
  OpenMediaFailedNote,
  useOpenMediaFile
} from '@/components/chat/media-attachment'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import { chunkByLines, SyntaxHighlighter } from '@/components/chat/shiki-highlighter'
import { ShowInFolder } from '@/components/chat/show-in-folder'
import { ZoomableImage } from '@/components/chat/zoomable-image'
import { ErrorBoundary } from '@/components/error-boundary'
import { Skeleton } from '@/components/ui/skeleton'
import { useContributions } from '@/contrib'
import { useMediaImage } from '@/hooks/use-media-image'
import { detectArtifact } from '@/lib/artifact-detect'
import { firstStrongDirection, markBidiIsolated } from '@/lib/bidi'
import { renderMediaTags } from '@/lib/chat-messages/parts'
import { ExternalLink, normalizeExternalUrl, PrettyLink } from '@/lib/external-link'
import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-open'
import { parseGithubPrUrl } from '@/lib/github-pr-links'
import { createMemoizedMathPlugin } from '@/lib/katex-memo'
import { parseLinearIssueUrl } from '@/lib/linear-issue-links'
import { parseMarkdownIntoBlocksCached } from '@/lib/markdown-blocks'
import { preprocessMarkdown } from '@/lib/markdown-preprocess'
import {
  isBlockedRemoteFileMediaPath,
  isFileMediaPath,
  isLocalFilesystemImageTarget,
  isMarkdownDocumentPath,
  isRelativeFileLinkTarget,
  mediaImagePathFromMarkdownHref,
  mediaKind,
  mediaMarkdownHref,
  mediaName,
  mediaPathFromMarkdownHref,
  validImageDimensions
} from '@/lib/media'
import { isWebKitEngine } from '@/lib/platform'
import { previewMarkdownHref, previewTargetFromMarkdownHref } from '@/lib/preview-targets'
import { proseLanguage } from '@/lib/prose-language'
import { remarkSoftBreaks } from '@/lib/remark-soft-breaks'
import { remarkWrittenListNumbers } from '@/lib/remark-written-list-numbers'
import { sessionRefFromMarkdownHref } from '@/lib/session-refs'
import { TOOL_MEDIA_RENDERER_AREA } from '@/lib/tool-media-renderers'
import { remarkTranscriptDirectives } from '@/lib/transcript-directives'
import { cn } from '@/lib/utils'
import { useForcedTextDirection } from '@/store/text-direction'

import { ArtifactCard } from './artifact-card'
import { CachedPluginBlock } from './cached-plugin-block'
import { SessionRefLink } from './directive-text'
import { detectEmbed, extractAlert, MarkdownAlert, RichCodeBlock, UrlEmbed } from './embeds'
import { GithubPrLink } from './github-pr-link'
import { LinearIssueLink } from './linear-issue-link'
import { ResizableMarkdownTable, ResizableMarkdownTh } from './markdown-table'
import { ToolMediaSlot } from './tool-media-slot'
import { paragraphPlainText, TranscriptDirectiveLeaf, useResolvedParagraph } from './transcript-directive'
import { type TranscriptOwner, TranscriptOwnerContext } from './transcript-owner-context'

// Math rendering plugin (KaTeX). Configured once at module scope — the
// plugin is stateless beyond its internal cache so re-creating per-render
// would needlessly thrash. We use a memoizing wrapper around rehype-katex
// (see lib/katex-memo.ts) so that during streaming we re-katex only the
// equations whose source actually changed since the last token. With the
// stock @streamdown/math plugin every equation re-renders on every token,
// which throttles UI updates badly for math-heavy responses; the memoized
// plugin keeps the steady-state work proportional to "new equations
// arriving" rather than "equations × tokens-per-second".
//
// `singleDollarTextMath: true` enables `$x^2$` for inline math (de-facto
// LLM convention). The default false-setting only accepts `$$...$$`.
const mathPlugin = createMemoizedMathPlugin({ singleDollarTextMath: true })

// No Streamdown code plugin: the `SyntaxHighlighter` override below replaces
// Streamdown's code renderer, so fenced code is highlighted by our own lazy
// highlighter (shiki-highlighter.tsx) and a plugin would be dead weight.
const PLUGINS = { math: mathPlugin }

interface MarkdownNode {
  children?: MarkdownNode[]
  properties?: Record<string, unknown>
  type: string
  url?: string
  value?: string
}

// File links whose text `preprocessMarkdown` cannot match whole: relative targets (`docs/guide.md`,
// `main.py:42`), inline-code labels, titles, parentheses. Runs before the URL hardener, which refuses them.
function remarkFileLinks() {
  return function visit(node: MarkdownNode): void {
    if (node.type === 'link' && node.url) {
      const relative = isRelativeFileLinkTarget(node.url)

      if (relative) {
        // The preview resolves against the session's cwd; the inline player needs a rooted path. A section
        // anchor or query (`guide.md#install`) is not part of the file name; a line reference is kept.
        node.url = previewMarkdownHref(node.url.replace(/(?:\?|#(?!L\d+(?:-L?\d+)?$)).*$/i, ''))
      } else if (isLocalFilesystemImageTarget(node.url)) {
        node.url = mediaKind(node.url) === 'file' ? previewMarkdownHref(node.url) : mediaMarkdownHref(node.url)
      }
    }

    node.children?.forEach(visit)
  }
}

const REMARK_PLUGINS = [
  ...Object.values(defaultRemarkPlugins),
  remarkFileLinks,
  remarkTranscriptDirectives,
  remarkSoftBreaks,
  remarkWrittenListNumbers
]

// Streamdown's URL hardener turns a refused link into inert text reading "label [blocked]". Most are
// ordinary links the model wrote, so keep the inert text and drop the suffix (#166225).
function rehypePlainRefusedLinks() {
  return function visit(node: MarkdownNode): void {
    if (
      String(node.properties?.title ?? '').startsWith('Blocked URL:') &&
      node.children?.at(-1)?.value === ' [blocked]'
    ) {
      node.children.pop()
      delete node.properties?.title
    }

    node.children?.forEach(visit)
  }
}

const REHYPE_PLUGINS = [rehypePlainRefusedLinks]

// Replaces Streamdown's `parseIncompleteMarkdown` (full-text remend per
// flush) with a tail-bounded repair. Must stay module-scope so the prop
// identity is stable across renders.
function preprocessWithTailRepair(text: string): string {
  try {
    const markdown = preprocessMarkdown(text)

    // A single line without repairable syntax needs no completion. Remend
    // also trims a trailing space, even on an otherwise plain line.
    if (!markdown.endsWith(' ') && !/[\r\n\\`*_~[\]<>$]/.test(markdown)) {
      return markdown
    }

    return tailBoundedRemend(markdown)
  } catch {
    return text
  }
}

function MediaAttachment({ path }: { path: string }) {
  // Never auto-read UNC or remote-host file:// media on render (triggers
  // silent Windows SMB/NTLM auth); keep an explicit click-to-open action.
  if (isBlockedRemoteFileMediaPath(path)) {
    return <OpenMediaAttachmentLink path={path} />
  }

  return mediaKind(path) === 'image' ? (
    <MarkdownImage alt={mediaName(path)} src={path} />
  ) : (
    <MediaPlaybackAttachment path={path} />
  )
}

// Authored labels can be formatted markdown — an inline-code label like
// [`v1.0.1`](url) arrives as a <code> element, not a plain string. Extract
// the text so MarkdownLink can pass it as `fallbackLabel`; dropping it sent
// the link down the title-fetch / URL-slug fallback path instead (#121321).
function childrenToText(children: unknown): string {
  return flattenChildrenToText(children).trim()
}

function flattenChildrenToText(node: unknown): string {
  if (node === null || node === undefined || typeof node === 'boolean') {
    return ''
  }

  if (typeof node === 'string' || typeof node === 'number') {
    return String(node)
  }

  if (Array.isArray(node)) {
    return node.map(flattenChildrenToText).join('')
  }

  if (isValidElement<{ children?: unknown }>(node)) {
    return flattenChildrenToText(node.props.children)
  }

  return ''
}

function isPrivateIPv4([a, b]: number[]): boolean {
  // 0/8, 10/8, 127/8, 169.254/16, 172.16/12, 192.168/16.
  return (
    a === 0 ||
    a === 10 ||
    a === 127 ||
    (a === 169 && b === 254) ||
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168)
  )
}

/** Loopback, unspecified, link-local and RFC 1918 hosts, read from the PARSED hostname, so decimal,
 *  octal, hex, dotted-unicode and percent-encoded spellings are already folded to one form. A bracketed
 *  IPv6 host never gets here: the renderer's URL hardening already shows such a link as blocked. */
function isPrivateNetworkHost(hostname: string): boolean {
  const host = hostname.toLowerCase().replace(/\.$/, '')

  if (host === 'localhost' || host.endsWith('.localhost')) {
    return true
  }

  const octets = host.split('.')

  return octets.length === 4 && octets.every(octet => /^\d{1,3}$/.test(octet)) && isPrivateIPv4(octets.map(Number))
}

/** In foreign history only an explicit web URL to a public host navigates, and only on a click: no
 *  preview card, title fetch, session reference or foreground file resolution, no credential-bearing
 *  URL, and nothing on this machine or its network. The anchor carries only the sanitized address. */
function PreviewOnlyMarkdownLink({ children, className, href }: ComponentProps<'a'>) {
  let target: URL | null = null

  try {
    target = href && /^https?:\/\//i.test(href.trim()) ? new URL(href.trim()) : null
  } catch {
    target = null
  }

  if (
    !target ||
    !['http:', 'https:'].includes(target.protocol) ||
    target.username ||
    target.password ||
    isPrivateNetworkHost(target.hostname)
  ) {
    return <span>{children}</span>
  }

  return (
    <ExternalLink className={cn('wrap-anywhere', className)} href={target.href}>
      {children}
    </ExternalLink>
  )
}

interface TrackedLinkInput {
  children: ReactNode
  className?: string
  props: Omit<ComponentProps<'a'>, 'children' | 'className' | 'href'>
  target: string
  text: string
}

/** A GitHub pull request or Linear issue link: a short label led by its live state glyph, with a
 *  hover card. A bare URL (or a label that only restates the reference) is shortened; any other
 *  authored label is kept as written. `null` for every other link. */
function trackedLinkPreview({ children, className, props, target, text }: TrackedLinkInput) {
  const prRef = parseGithubPrUrl(target)

  if (prRef) {
    return (
      <GithubPrLink className={className} href={target} label={text} prRef={prRef} {...props}>
        {children}
      </GithubPrLink>
    )
  }

  const issueRef = parseLinearIssueUrl(target)

  if (issueRef) {
    return (
      <LinearIssueLink className={className} href={target} issueRef={issueRef} label={text} {...props}>
        {children}
      </LinearIssueLink>
    )
  }

  return null
}

function TranscriptSessionRefLink({ value }: { value: string }) {
  return <SessionRefLink source={useTranscriptOwner()} value={value} />
}

function renderInternalMarkdownLink(href: string | undefined, children: ReactNode): ReactNode | null {
  const mediaImagePath = mediaImagePathFromMarkdownHref(href)

  if (mediaImagePath) {
    return <MarkdownImage alt={childrenToText(children) || mediaName(mediaImagePath)} src={mediaImagePath} />
  }

  const mediaPath = mediaPathFromMarkdownHref(href)

  if (mediaPath) {
    // A delivered markdown document is renderable content, not an opaque
    // download: route it to the preview rail (which renders .md with a
    // rendered/source toggle) instead of the download-link fallback that
    // `mediaKind() === 'file'` would produce. (#84951)
    //
    // Non-media files (PDFs, data files, anything outside MEDIA_BY_EXT):
    // MediaAttachment's kind==='file' branch is a degraded dead-end (bare
    // "Open <name>" anchor). Route through the preview pipeline instead —
    // the same file card + "Open preview" the bare-path markdown-link
    // branch below produces — so MEDIA: uniformly delivers the richest
    // rendering for every file type.
    const builtIn =
      isMarkdownDocumentPath(mediaPath) || mediaKind(mediaPath) === 'file' ? (
        <PreviewAttachment target={mediaPath} />
      ) : (
        <MediaAttachment path={mediaPath} />
      )

    // The plugin that owns the tool which produced this file may draw it instead.
    return <ToolMediaSlot path={mediaPath}>{builtIn}</ToolMediaSlot>
  }

  const previewTarget = previewTargetFromMarkdownHref(href)

  if (previewTarget) {
    return <PreviewAttachment target={previewTarget} />
  }

  const sessionRef = sessionRefFromMarkdownHref(href)

  return sessionRef ? <TranscriptSessionRefLink value={sessionRef} /> : null
}

/** Rooms and scheduled reports were not written in the viewing chat's working directory, so a relative
 *  file link there could open another project's file. It stays plain text. */
function RootedMarkdownLink(props: ComponentProps<'a'>) {
  const target = previewTargetFromMarkdownHref(props.href)

  return target && isRelativeFileLinkTarget(target) ? <span>{props.children}</span> : <MarkdownLink {...props} />
}

function MarkdownLink({ children, className, href, ...props }: ComponentProps<'a'>) {
  const internalLink = renderInternalMarkdownLink(href, children)

  if (internalLink) {
    return internalLink
  }

  const target = href ? normalizeExternalUrl(href) : href

  if (!target || !/^https?:\/\//i.test(target)) {
    // A plain filesystem href (`[report](/home/user/report.md)`, `file://…`,
    // `~/notes.md`, `C:\…`) names a file on the AGENT's machine. A bare
    // anchor is a dead link there — file:// is blocked in the renderer, and
    // on a remote gateway the path isn't even on this disk. Route it through
    // the preview pipeline instead: normalizeOrLocalPreviewTarget resolves at
    // VIEW time against the session's backend (local reads the file directly;
    // remote fetches it over the authenticated /api/fs bridge), so the same
    // transcript works from every machine that opens it. Media extensions
    // keep their richer inline player.
    const fileHref = href && !href.startsWith('#') && isFileMediaPath(href) ? href : null

    if (fileHref) {
      return (
        <ToolMediaSlot path={fileHref}>
          {mediaKind(fileHref) === 'file' ? (
            <PreviewAttachment target={fileHref} />
          ) : (
            <MediaAttachment path={fileHref} />
          )}
        </ToolMediaSlot>
      )
    }

    const externalNonHttp = Boolean(href && !href.startsWith('#'))

    return (
      <a
        className={cn('ref wrap-anywhere', className)}
        href={href}
        rel={externalNonHttp ? 'noopener noreferrer' : undefined}
        target={externalNonHttp ? '_blank' : undefined}
        {...props}
        onAuxClick={event => {
          props.onAuxClick?.(event)

          if (externalNonHttp) {
            handleExternalAnchorAuxClick(event, href)
          }
        }}
        onClick={event => {
          props.onClick?.(event)

          if (externalNonHttp) {
            handleExternalAnchorClick(event, href)
          }
        }}
      >
        {children}
      </a>
    )
  }

  const text = childrenToText(children)

  // Bare autolink → inline rich embed when a provider matches. Labeled links
  // (`[watch](url)`) stay plain. Desktop only (webview / iframe renderers).
  if (window.hermesDesktop && text && normalizeExternalUrl(text) === target) {
    const embed = detectEmbed(target)

    if (embed) {
      return <UrlEmbed descriptor={embed} />
    }
  }

  const tracked = trackedLinkPreview({ children, className, props, target, text })

  if (tracked) {
    return tracked
  }

  // Always pass the link's own text as the fallback label so a bare URL stays
  // fully visible (#121007): previously this was `undefined` when the child
  // text matched the target URL (the bare-autolink case), so PrettyLink fell
  // through to urlSlugTitleLabel — a host-only label like `ncpssd.org` with
  // the address readable only via hover/inspect. The full URL is the label the
  // sender actually wrote into the chat. Labeled links are unchanged: their
  // authored label already wins display by design.
  const fallbackLabel = text || undefined

  return (
    <PrettyLink className={cn('wrap-anywhere', className)} fallbackLabel={fallbackLabel} href={target} {...props} />
  )
}

// Generated/inline media often arrives as image markdown — `![clip](clip.mp4)`.
// A raw <img> with a video/audio source renders a broken-image icon (the file is
// valid, the browser just can't paint it as an image), so route those sources to
// MediaAttachment, which picks the right <video>/<audio> element (streaming
// protocol + open-externally fallback) by media kind. Detection is
// extension-based via mediaKind(); an extension-less/data/blob video URL still
// resolves to 'file' and falls through to the image path as before.
//
// This is split from the image path because that path is built on hooks: a
// conditional return inside it would have to sit after every hook call, which
// would still fire an image resolve for media we never render as an image.
export function MarkdownImage(props: ComponentProps<'img'>) {
  const rawSrc = typeof props.src === 'string' ? props.src : ''

  // Never auto-fetch UNC or remote-host file:// targets from markdown: on
  // Windows, stat/read opens an outbound SMB session with NTLM auth on render.
  if (isBlockedRemoteFileMediaPath(rawSrc)) {
    return null
  }

  const kind = rawSrc ? mediaKind(rawSrc) : 'file'

  // Assistant-authored remote media is untrusted content. Rendering it as an
  // <img>, <video>, or <audio> causes the renderer to fetch the URL merely by
  // displaying a reply, which lets prompt-injected text exfiltrate data without
  // a click. Keep the explicit-open affordance while retaining automatic
  // previews for local and tool-produced media.
  if (/^https?:\/\//i.test(rawSrc)) {
    // PrettyLink trims the label and fetches the page title when it comes up
    // empty, so a whitespace-only alt would still make the renderer contact
    // the remote host. Trim here and fall back to a fixed label.
    const label = String(props.alt ?? '').trim() || 'Open media'
    return <PrettyLink fallbackLabel={label} href={normalizeExternalUrl(rawSrc)} />
  }

  if (kind === 'video' || kind === 'audio') {
    return <MediaAttachment path={rawSrc} />
  }

  return <MarkdownImageContent {...props} />
}

// A cold frame is ~4:3 because that is the envelope an image can occupy here
// (--image-preview-max-width x --image-preview-height): every shape, portrait
// included, fits at the size it would have without a reserved frame. A 16:9
// box shrank every narrower image (a 1080x1920 portrait to 172x306). Warm
// mounts use the measured size instead.
const COLD_IMAGE_RATIO = 4 / 3

function MarkdownImageContent({
  className,
  src,
  alt,
  width,
  height,
  onLoad,
  onError,
  style,
  ...props
}: ComponentProps<'img'>) {
  const rawSrc = typeof src === 'string' ? src : ''
  const image = useMediaImage(rawSrc, COLD_IMAGE_RATIO, validImageDimensions(width, height))
  const { open, openFailed } = useOpenMediaFile(rawSrc)
  const name = mediaName(rawSrc || String(alt || 'image'))

  if (!rawSrc) {
    return null
  }

  // A broken link has nothing to reserve space for: one line, not an empty
  // frame. The one-time shift on error is the lesser cost.
  if (image.failed) {
    return (
      <span className="my-2 block text-sm text-muted-foreground" data-slot="aui_markdown-image">
        Couldn&apos;t load {name}.{' '}
        <button className="ref font-medium text-foreground" onClick={open} type="button">
          Open image
        </button>{' '}
        <ShowInFolder className="inline-grid align-middle" path={rawSrc} />
        {openFailed && <OpenMediaFailedNote name={name} />}
      </span>
    )
  }

  // The image keeps its natural size (never upscaled) inside the fixed frame;
  // the w-fit container hugs it so the download button and shadow sit on the
  // image, not on the letterbox. Without a frame (a source that failed last
  // time) it lays out as a plain capped image, like before frames existed.
  // The click target takes the frame's height so the image's max-h-full has a
  // definite height to resolve against. Without it a portrait image ignores
  // the cap and paints over the text below the frame (#154409). A button
  // centres its content vertically, so it is a top-aligned flex box: a shorter
  // image stays at the top, under the download button.
  const framed = Boolean(image.frameStyle)

  return (
    // A wide picture leaves the bottom of its frame empty. The frame takes no
    // clicks, so that part opens nothing (#170030); the picture and the buttons
    // on it take theirs back.
    <span
      className={cn('relative my-2 block max-w-full', framed && 'pointer-events-none')}
      data-slot="aui_markdown-image"
      style={image.frameStyle}
    >
      {image.src ? (
        <ZoomableImage
          {...props}
          alt={alt}
          buttonClassName={framed ? 'flex h-full items-start' : undefined}
          className={cn(
            'm-0 block h-auto w-auto max-w-full rounded-lg object-scale-down shadow-[0_0.0625rem_0.125rem_color-mix(in_srgb,#000_4%,transparent),0_0.625rem_1.5rem_color-mix(in_srgb,#000_5%,transparent)]',
            framed ? 'max-h-full pointer-events-auto' : 'max-h-(--image-preview-height)',
            className
          )}
          containerClassName={
            framed
              ? 'absolute left-0 top-0 block h-full w-fit'
              : 'block w-fit max-w-[min(100%,var(--image-preview-max-width))]'
          }
          filePath={rawSrc}
          onError={event => {
            image.onError()
            onError?.(event)
          }}
          onLoad={event => {
            image.onLoad(event.currentTarget)
            onLoad?.(event)
          }}
          src={image.src}
          style={style}
        />
      ) : (
        <span className={cn('block overflow-hidden text-sm text-muted-foreground', framed && 'absolute inset-0')}>
          Loading {name}...
        </span>
      )}
    </span>
  )
}

interface MarkdownTextSurfaceProps {
  containerClassName?: string
  containerProps?: ComponentProps<'div'>
  /** This text is the model's private scratchpad (reasoning), so nothing in it
   *  may be promoted into app chrome: no artifact cards from fenced blocks (a
   *  draft must not register artifact versions), and no transcript directives
   *  (a directive the model was only reminding itself about would otherwise
   *  mount a live plugin card inside the thinking block). */
  scratchpad?: boolean
  /** Disable artifact-card promotion for fenced blocks (reasoning text — a
   *  model's scratchpad draft must not register artifact versions). */
  disableArtifacts?: boolean
  /** Foreign history must not load images or mount live transcript directives. */
  previewOnly?: boolean
  /** The text was written in this session's working directory, so relative file links resolve there. */
  relativeFileLinks?: boolean
  /** Re-render the direct text nodes of paragraph-level containers (p / li /
   *  td) — a transcript surface styles its own inline tokens (a Bot Mode room's
   *  routed @mentions) without owning the Markdown pipeline. Nested inline
   *  markup and code are left as rendered. */
  decorateText?: (children: ReactNode) => ReactNode
  /** The reader's explicit Text direction (Appearance). Stamped on the root
   *  and on every prose block, overriding the per-block first-strong direction
   *  Auto computes; undefined is Auto and leaves the root attribute-free. */
  textDirection?: 'ltr' | 'rtl'
}

// Headings shrink to chat scale rather than the prose default (h1≈xl). Kept
// table-driven so adding/tweaking levels is one row.
const HEADING_SIZES: Record<'h1' | 'h2' | 'h3' | 'h4', string> = {
  h1: 'text-[1.25em] tracking-tight',
  h2: 'text-[1.15em] tracking-tight',
  h3: 'text-[1.075em]',
  h4: 'text-[1em]'
}

const MARKDOWN_CONTAINER_CLASS_NAME = cn(
  'aui-md prose w-full min-w-0 max-w-none overflow-hidden text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground',
  'prose-p:leading-(--dt-line-height) prose-li:leading-(--dt-line-height)',
  'prose-headings:text-foreground prose-strong:text-foreground',
  // Typography styles `pre` as a dark slab: light text (`--tw-prose-pre-code`,
  // gray-200) on a dark bg. We strip its bg for our own light code card but its
  // near-white foreground survives — invisible under the highlighter's opaque token
  // spans, but it's what un-highlighted text inherits (streaming delay,
  // Suspense fallback, budget-exceeded blocks): unreadable in light mode.
  'prose-pre:text-foreground',
  'prose-a:break-words prose-p:[overflow-wrap:anywhere]',
  'prose-li:marker:text-muted-foreground/70',
  'prose-code:rounded-[0.25rem] prose-code:px-[0.1875rem] prose-code:py-px prose-code:font-mono prose-code:text-[0.9em] prose-code:font-normal prose-code:before:content-none prose-code:after:content-none',
  '[&>*:first-child]:mt-0 [&>*:last-child]:mb-0 [&>*+*]:mt-(--paragraph-gap)'
)

const MAX_MARKDOWN_CHARS = 200_000

function HugeTextFallback({ containerClassName, text }: { containerClassName?: string; text: string }) {
  const chunks = useMemo(() => chunkByLines(text, 200), [text])

  return (
    <div
      className={cn(
        'aui-md w-full max-w-none overflow-hidden rounded-[0.625rem] border border-(--ui-stroke-tertiary) font-mono text-[0.7rem] leading-relaxed text-foreground/90',
        containerClassName
      )}
    >
      <ExpandableBlock className="p-2">
        {chunks.map((chunk, index) => (
          <div
            className={cn(
              'whitespace-pre-wrap wrap-anywhere',
              // Wrapped lines make the height estimate wrong; see TurnRow (thread/list.tsx) for WebKit.
              !isWebKitEngine() && '[content-visibility:auto]'
            )}
            key={index}
            style={{ containIntrinsicSize: `auto ${chunk.lines * 16}px` }}
          >
            {chunk.text}
          </div>
        ))}
      </ExpandableBlock>
    </div>
  )
}

// Whether the surface's message is still streaming. Read through context, not
// closed over by the `components` table: a table that changes identity when
// the stream ends fails every Block's memo, so the whole message re-parses
// once and every code subtree remounts. Only the consumers below re-render.
const MarkdownStreamingContext = createContext(false)

const BLOCK_TAG_RE = /^(?:blockquote|h[1-6]|ol|p|pre|table|ul)$/

/** A list item's own line in its language. The blocks nested in the item stay outside, so they
 *  neither vote on it nor inherit it. */
function itemProse(children: ReactNode): ReactNode {
  const parts = Array.isArray(children) ? (children as ReactNode[]) : [children]

  const nested = parts.findIndex(
    part => isValidElement<{ node?: { tagName?: string } }>(part) && BLOCK_TAG_RE.test(part.props.node?.tagName ?? '')
  )

  const own = nested < 0 ? parts : parts.slice(0, nested)
  const lang = proseLanguage(own)

  return lang
    ? [
        <span key="own" lang={lang}>
          {own}
        </span>,
        ...parts.slice(own.length)
      ]
    : children
}

// Text direction is resolved from each component's own subtree instead of
// relying on the browser's `dir="auto"`. Auto voters (paragraphs, headings,
// list/quote boxes, table cells) walk their children for the first strong
// letter, so a Hebrew `ol` nested in an English `ul` — or a table holding the
// only text inside a quote — still contributes its text to the outer box.
// HTML's dir=auto algorithm would skip a descendant that already carries a
// concrete `dir`; computing it here avoids that conflict entirely.
//
// Code and reference chips are isolated runs (see lib/bidi): they never vote,
// and a block with no strong letter at all stays attribute-free so it inherits
// its container (numeric table cells, a chip-only paragraph).
function resolveAutoDir(boxDir: 'auto' | 'ltr' | 'rtl', children: ReactNode) {
  return boxDir === 'auto' ? firstStrongDirection(children) : boxDir
}

const parseSettledMarkdownIntoBlocksCached = (markdown: string) => parseMarkdownIntoBlocksCached(markdown, false)

/**
 * Paragraph override. Almost always a plain `<p>` — but a paragraph that is
 * exactly one `::name{...}` directive claimed by a plugin renders as that
 * plugin's transcript component instead (`transcript.directives` area). The
 * claim check subscribes to the registry, so hot-loading a plugin upgrades
 * already-rendered directives in place; unclaimed directives stay prose.
 */
function MarkdownParagraph({
  children,
  className,
  scratchpad,
  ...props
}: ComponentProps<'p'> & { scratchpad?: boolean }) {
  const streaming = useContext(MarkdownStreamingContext)
  const plain = paragraphPlainText(children)
  const resolved = useResolvedParagraph(scratchpad ? null : plain)
  // A plugin's tool media renderer draws block content (a card, a viewer), which
  // a <p> cannot hold; a paragraph delivering a MEDIA: file becomes a <div> then.
  const blockMedia = useContributions(TOOL_MEDIA_RENDERER_AREA).length > 0 && holdsMediaLink(children)

  // Vertical rhythm is owned by styles.css (`--paragraph-gap`), which must
  // out-specify Tailwind Typography's `prose` margins — so no `my-*` here.
  const paragraphClass = cn('wrap-anywhere leading-(--dt-line-height)', className)

  // A paragraph that is one directive renders as the card alone; one that
  // ends in a directive renders as its sentence followed by the card.
  if (resolved) {
    return (
      <>
        {resolved.map((segment, index) => {
          if (segment.kind === 'directive') {
            return <TranscriptDirectiveLeaf key={index} streaming={streaming} text={segment.source} />
          }

          if (segment.kind === 'pending') {
            return <Skeleton aria-hidden className="h-10 w-full max-w-sm" data-directive-pending="" key={index} />
          }

          return (
            <p className={paragraphClass} key={index} lang={proseLanguage(segment.text)} {...props}>
              {segment.text.trim()}
            </p>
          )
        })}
      </>
    )
  }

  if (blockMedia) {
    return (
      <div className={paragraphClass} data-tool-media-paragraph="" {...(props as ComponentProps<'div'>)}>
        {children}
      </div>
    )
  }

  return (
    <p className={paragraphClass} lang={proseLanguage(children)} {...props}>
      {children}
    </p>
  )
}

// Every link `MarkdownLink` may hand to a `ToolMediaSlot` (a `MEDIA:` href or a
// bare file path), at any depth (`**[model](/out/a.glb)**`).
function holdsMediaLink(children: ReactNode): boolean {
  return Children.toArray(children).some(child => {
    if (!isValidElement<{ children?: ReactNode; href?: unknown }>(child)) {
      return false
    }

    const href = typeof child.props.href === 'string' ? child.props.href : ''

    return (
      (href !== '' && (mediaPathFromMarkdownHref(href) !== null || (!href.startsWith('#') && isFileMediaPath(href)))) ||
      holdsMediaLink(child.props.children)
    )
  })
}

interface MarkdownCodeBlockProps extends SyntaxHighlighterProps {
  /** Fenced blocks may promote to artifact cards (assistant answers only). */
  artifacts: boolean
  previewOnly?: boolean
}

// ```mermaid / ```svg fences route to their lazy renderers; substantial
// html/svg/code fences promote to an artifact card that opens in the right
// rail; every other language falls back to the syntax-highlighted code block,
// which stays plain while streaming and highlights once the stream ends.
function MarkdownCodeBlock({ artifacts, previewOnly, ...props }: MarkdownCodeBlockProps) {
  const streaming = useContext(MarkdownStreamingContext)
  // Scope the pulsing glow/mask to a fence that is still open at the stream tail
  // so closed fences drop their animated compositor layer while the rest of the
  // reply streams; `defer` stays message-scoped so Shiki waits until settlement.
  const fenceIncomplete = useIsCodeFenceIncomplete()
  const fenceStreaming = streaming && fenceIncomplete
  const artifact = artifacts ? detectArtifact(props.language, props.code) : null

  if (artifact) {
    return <ArtifactCard code={props.code} detection={artifact} streaming={streaming} />
  }

  // Foreign text never draws: a ```svg or ```mermaid fence shows its source.
  if (previewOnly) {
    return <SyntaxHighlighter {...props} defer={streaming} streaming={fenceStreaming} />
  }

  return (
    <RichCodeBlock
      code={props.code}
      fallback={<SyntaxHighlighter {...props} defer={streaming} streaming={fenceStreaming} />}
      language={props.language}
      streaming={streaming}
    />
  )
}

/** Inline code is always an isolated LTR run, both on the DOM and to
 *  firstStrongDirection. */
const InlineCode = ({ className, ...props }: ComponentProps<'code'>) => (
  <code className={className} dir="ltr" {...props} />
)

markBidiIsolated(InlineCode)
markBidiIsolated(MarkdownCodeBlock)

function MarkdownTextSurface({
  containerClassName,
  containerProps,
  decorateText,
  disableArtifacts,
  previewOnly,
  relativeFileLinks,
  scratchpad,
  textDirection
}: MarkdownTextSurfaceProps) {
  // The whole surface renders the DEFERRED part. StreamdownTextPrimitive runs
  // `preprocess` (full-text regex passes + the remend boundary scan, O(N)) on
  // its context part before its own `defer`, i.e. at urgent priority on every
  // flush. Deferring the part here and republishing it below means the urgent
  // render sees an unchanged part and bails out; all text work (preprocess,
  // split, parse) runs only in the interruptible deferred render.
  const { status, text } = useDeferredValue(useMessagePartText())
  // List/quote boxes resolve from content under Auto (see the ul/ol/blockquote
  // notes below); an explicit choice replaces that vote rather than nesting it.
  const boxDir = textDirection ?? 'auto'

  const surfaceContainerProps = useMemo(
    () => (textDirection ? { ...containerProps, dir: textDirection } : containerProps),
    [containerProps, textDirection]
  )

  const isStreaming = status.type === 'running'

  const components = useMemo(
    () =>
      ({
        h1: function Heading1({ children, className, ...props }: ComponentProps<'h1'>) {
          const dir = resolveAutoDir(boxDir, children)

          return (
            <h1
              className={cn('my-1 font-semibold', HEADING_SIZES.h1, className)}
              dir={dir}
              lang={proseLanguage(children)}
              {...props}
            >
              {children}
            </h1>
          )
        },
        h2: function Heading2({ children, className, ...props }: ComponentProps<'h2'>) {
          const dir = resolveAutoDir(boxDir, children)

          return (
            <h2
              className={cn('my-1 font-semibold', HEADING_SIZES.h2, className)}
              dir={dir}
              lang={proseLanguage(children)}
              {...props}
            >
              {children}
            </h2>
          )
        },
        h3: function Heading3({ children, className, ...props }: ComponentProps<'h3'>) {
          const dir = resolveAutoDir(boxDir, children)

          return (
            <h3
              className={cn('my-1 font-semibold', HEADING_SIZES.h3, className)}
              dir={dir}
              lang={proseLanguage(children)}
              {...props}
            >
              {children}
            </h3>
          )
        },
        h4: function Heading4({ children, className, ...props }: ComponentProps<'h4'>) {
          const dir = resolveAutoDir(boxDir, children)

          return (
            <h4
              className={cn('my-1 font-semibold', HEADING_SIZES.h4, className)}
              dir={dir}
              lang={proseLanguage(children)}
              {...props}
            >
              {children}
            </h4>
          )
        },
        // h5/h6 are rare in transcripts; they keep their scale and only join
        // the same per-block direction contract.
        h5: function Heading5({ children, className, ...props }: ComponentProps<'h5'>) {
          const dir = resolveAutoDir(boxDir, children)

          return (
            <h5 className={className} dir={dir} lang={proseLanguage(children)} {...props}>
              {children}
            </h5>
          )
        },
        h6: function Heading6({ children, className, ...props }: ComponentProps<'h6'>) {
          const dir = resolveAutoDir(boxDir, children)

          return (
            <h6 className={className} dir={dir} lang={proseLanguage(children)} {...props}>
              {children}
            </h6>
          )
        },
        // Each prose block resolves its own box direction from its first strong
        // character, so alignment and (for list/quote boxes below) markers and
        // borders follow the text instead of the surface's LTR chrome. The
        // concrete value is computed from the subtree, not delegated to
        // `dir="auto"`, so blocks nested in a list/quote still vote on it.
        p: function Paragraph({ children, ...props }: ComponentProps<'p'>) {
          const dir = resolveAutoDir(boxDir, children)

          return previewOnly ? (
            <p dir={dir} lang={proseLanguage(children)} {...props}>
              {decorateText ? decorateText(children) : children}
            </p>
          ) : (
            <MarkdownParagraph {...props} dir={dir} scratchpad={scratchpad}>
              {decorateText ? decorateText(children) : children}
            </MarkdownParagraph>
          )
        },
        a: previewOnly ? PreviewOnlyMarkdownLink : relativeFileLinks ? MarkdownLink : RootedMarkdownLink,
        // Inline code is an isolated LTR run: it never votes on the block's
        // direction and keeps its own order, matching the CSS isolate below.
        // Fenced code never reaches this override; it goes through the code
        // plugin's CodeCard path.
        inlineCode: InlineCode,
        // `---` as quiet spacing, not a heavy full-width rule.
        hr: (_props: ComponentProps<'hr'>) => <div aria-hidden className="my-3" />,
        // Lists and blockquotes have chrome that sits *beside* the text
        // (markers, the quote border), and that side is driven by the CSS
        // `direction` of the box, which `unicode-bidi: plaintext` never
        // touches — an RTL list otherwise renders its numbers stranded at
        // the far left. Their direction comes from their own first strong
        // character (nested blocks included) — an English `ul` holding a
        // Hebrew `ol` keeps the outer box LTR while the inner one resolves
        // RTL, and a quote holding only an RTL table/list follows it. The
        // plaintext rules in styles.css keep owning per-line text direction.
        // A `> [!NOTE]`/`[!WARNING]`/... blockquote renders as a GFM alert
        // callout; everything else stays a plain quote.
        blockquote: function BlockQuote({ children, className, ...props }: ComponentProps<'blockquote'>) {
          const alert = extractAlert(children)

          if (alert) {
            return <MarkdownAlert type={alert.type}>{alert.body}</MarkdownAlert>
          }

          return (
            <blockquote
              className={cn('border-s-2 border-(--ui-stroke-tertiary) ps-3 text-muted-foreground italic', className)}
              dir={resolveAutoDir(boxDir, children)}
              {...props}
            >
              {children}
            </blockquote>
          )
        },
        ul: function BulletList({ children, className, ...props }: ComponentProps<'ul'>) {
          return (
            <ul className={cn('my-1 gap-0', className)} dir={resolveAutoDir(boxDir, children)} {...props}>
              {children}
            </ul>
          )
        },
        ol: function NumberedList({ children, className, ...props }: ComponentProps<'ol'>) {
          return (
            <ol className={cn('my-1 gap-0', className)} dir={resolveAutoDir(boxDir, children)} {...props}>
              {children}
            </ol>
          )
        },
        // A list item inherits the direction its list box resolved: the marker
        // belongs to the list's resolved side, so an item must not flip that
        // chrome with a per-item vote. Mixed-language lines are handled by the
        // plaintext rule in styles.css.
        li: function ListItem({ children, className, ...props }: ComponentProps<'li'>) {
          return (
            <li
              className={cn('leading-(--dt-line-height)', className)}
              dir={boxDir === 'auto' ? undefined : boxDir}
              {...props}
            >
              {itemProse(decorateText ? decorateText(children) : children)}
            </li>
          )
        },
        // Columns are drag-resizable; the widths live outside the transcript
        // (see markdown-table-widths.ts) so a new turn or a session switch
        // doesn't undo a resize.
        table: ResizableMarkdownTable,
        thead: ({ className, ...props }: ComponentProps<'thead'>) => (
          <thead className={cn('m-0 bg-muted/35 text-muted-foreground', className)} {...props} />
        ),
        th: ({ children, className, ...props }: ComponentProps<'th'>) => (
          <ResizableMarkdownTh
            className={className}
            dir={resolveAutoDir(boxDir, children)}
            lang={proseLanguage(children)}
            {...props}
          >
            {children}
          </ResizableMarkdownTh>
        ),
        // A cell resolves its own text's direction; digits/punctuation-only
        // cells (123, $42.00, —) stay attribute-free and inherit the table's
        // direction, so a numeric column in an RTL table still aligns right.
        td: ({ children, className, ...props }: ComponentProps<'td'>) => (
          <td
            className={cn(
              'px-2.5 py-1.5 align-top text-[length:var(--conversation-text-font-size)] leading-snug',
              className
            )}
            dir={resolveAutoDir(boxDir, children)}
            lang={proseLanguage(children)}
            {...props}
          >
            {decorateText ? decorateText(children) : children}
          </td>
        ),
        img: previewOnly ? ({ alt }: ComponentProps<'img'>) => <span>{alt}</span> : MarkdownImage,
        SyntaxHighlighter: (props: SyntaxHighlighterProps) => (
          <MarkdownCodeBlock
            {...props}
            artifacts={!(disableArtifacts || previewOnly || scratchpad)}
            previewOnly={previewOnly}
          />
        )
      }) as StreamdownTextComponents,
    [boxDir, decorateText, disableArtifacts, previewOnly, relativeFileLinks, scratchpad]
  )

  if (text.length > MAX_MARKDOWN_CHARS) {
    return <HugeTextFallback containerClassName={containerClassName} text={text} />
  }

  return (
    // Last line of defence for the whole markdown surface — assistant answers,
    // reasoning, tool output and user bubbles all render through here.
    //
    // The pipeline is recursive in several places we don't own (parse5 →
    // `hast-util-from-parse5` on raw HTML, `mdast-util-to-hast` on nested
    // block structure), so pathological content can still throw
    // `RangeError: Maximum call stack size exceeded` from inside Streamdown's
    // render. `clampHtmlNestingDepth` removes the reachable cause we found;
    // this catches whatever we haven't. Without it the throw reaches
    // MessageRenderBoundary, which replaces the whole turn with an error card
    // on every reload, because the offending message is replayed from the
    // session each time.
    //
    // Degrading to HugeTextFallback keeps the text readable and the rest of
    // the transcript alive. The error stays latched for this surface: content
    // that overflowed the stack will overflow again, and remounting per token
    // during streaming would cost far more than the plain rendering saves.
    <ErrorBoundary
      fallback={() => <HugeTextFallback containerClassName={containerClassName} text={text} />}
      label="markdown-render"
    >
      <MarkdownStreamingContext value={isStreaming}>
        <TextMessagePartProvider isRunning={isStreaming} text={text}>
          <StreamdownTextPrimitive
            BlockComponent={CachedPluginBlock}
            components={components}
            containerClassName={cn(MARKDOWN_CONTAINER_CLASS_NAME, containerClassName)}
            containerProps={surfaceContainerProps}
            lineNumbers={false}
            mode="streaming"
            // Incomplete-markdown repair runs in preprocessWithTailRepair on the
            // full accumulated text; the built-in tail-bounded remend is disabled
            // because a custom parseMarkdownIntoBlocksFn is supplied, and
            // parseIncompleteMarkdown stays false to avoid a second full-text
            // remend pass.
            parseIncompleteMarkdown={false}
            parseMarkdownIntoBlocksFn={
              isStreaming ? parseMarkdownIntoBlocksCached : parseSettledMarkdownIntoBlocksCached
            }
            plugins={PLUGINS}
            preprocess={preprocessWithTailRepair}
            rehypePlugins={REHYPE_PLUGINS}
            remarkPlugins={REMARK_PLUGINS}
          />
        </TextMessagePartProvider>
      </MarkdownStreamingContext>
    </ErrorBoundary>
  )
}

interface MarkdownTextContentProps extends MarkdownTextSurfaceProps {
  isRunning: boolean
  text: string
}

/** Render raw assistant-style message text through the complete Desktop text
 * pipeline. `MEDIA:` directives must be transformed before Markdown rendering
 * so the canonical link component can route them to inline players/previews.
 * Fenced blocks stay plain code (`disableArtifacts`): a transcript rendered
 * outside a session — a Bot Mode group room — has no session to own artifact
 * versions. `media={false}` leaves `MEDIA:` lines as prose: media paths resolve
 * against the ACTIVE gateway, so a message written on another machine (a
 * Connections Bot in a cross-machine room) must not have its path read here —
 * that is a broken image at best and a same-path local file at worst. Such
 * history also passes `previewOnly`: Markdown images, file links, live
 * directive cards and rich fences (```svg, ```mermaid, ```listing, shown as
 * their source) stay inert, and only an explicit web link to a public host
 * opens, on a click.
 * `owner` is the machine and profile of the agent that wrote the text, when that is certain: a
 * `::setting` row acts on it. Without one the row is a link, never the main chat's setting. */
export function MessageTextContent({
  decorateText,
  media = true,
  owner = null,
  previewOnly = false,
  text
}: Pick<MarkdownTextSurfaceProps, 'decorateText' | 'previewOnly'> & {
  media?: boolean
  owner?: null | TranscriptOwner
  text: string
}) {
  return (
    <TranscriptOwnerContext value={owner}>
      <MarkdownTextContent
        decorateText={decorateText}
        disableArtifacts
        isRunning={false}
        previewOnly={previewOnly}
        text={media ? renderMediaTags(text) : text}
      />
    </TranscriptOwnerContext>
  )
}

export function MarkdownTextContent({ isRunning, text, ...surfaceProps }: MarkdownTextContentProps) {
  // No `smooth` on purpose — same as the assistant answer. `TextMessagePartProvider`
  // mints a fresh part object on every `text` change, and useSmooth resets its
  // reveal to empty whenever the part identity changes, so a smoothed reasoning
  // stream re-types from the first character on every delta (the flash). Token-
  // streaming reasoners (R1/Qwen/GLM/Claude thinking) hit it hardest; GPT-5's
  // coarse summary updates too rarely to notice. Plain append matches the answer.
  return (
    <TextMessagePartProvider isRunning={isRunning} text={text}>
      <MarkdownTextSurface {...surfaceProps} />
    </TextMessagePartProvider>
  )
}

const MarkdownTextImpl = ({
  containerProps
}: Partial<TextMessagePartProps> & Pick<MarkdownTextSurfaceProps, 'containerProps'> = {}) => {
  const textDirection = useForcedTextDirection()

  return <MarkdownTextSurface containerProps={containerProps} relativeFileLinks textDirection={textDirection} />
}

export const MarkdownText = memo(MarkdownTextImpl)
