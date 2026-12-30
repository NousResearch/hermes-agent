---
title: "Socialrobot Content Repurposing — Repurpose long-form content into multi-platform posts"
sidebar_label: "Socialrobot Content Repurposing"
description: "Repurpose long-form content into multi-platform posts"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Socialrobot Content Repurposing

Repurpose long-form content into multi-platform posts.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/social-media/socialrobot-content-repurposing` |
| Path | `optional-skills/social-media/socialrobot-content-repurposing` |
| Version | `0.1.0` |
| Author | Nicolas Torres (ntgussoni), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `Social-Media`, `Content`, `Repurposing`, `MCP` |
| Related skills | [`socialrobot-scheduling`](../../optional/social-media/social-media-socialrobot-scheduling.md), [`social-media-content-calendar`](../../optional/creative/creative-social-media-content-calendar.md), [`humanizer`](../../bundled/creative/creative-humanizer.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# SocialRobot Content Repurposing Skill

Turn one long-form source (blog post, video, newsletter) into platform-adapted
posts through the SocialRobot MCP server. If the connected server advertises a
post-creation workflow resource, read it with `read_resource` for media upload
and per-platform fields. This skill covers the adaptation: one distinct post
per platform, within each platform's length limits, with every claim traceable
to the source. It does not write copy with no source; pair it with
`social-media-content-calendar` and `humanizer` for that.

## When to Use

- "Repurpose this blog post into posts for LinkedIn, X, and Instagram."
- "Turn this YouTube video into a TikTok, a Threads post, and a pin."
- "Make a launch announcement for all my connected platforms."
- "We published a newsletter, give me a week of posts from it."

Don't use for: writing original posts with no source (use
`social-media-content-calendar` plus `humanizer`), or posting one piece of copy
to every platform unchanged (that is exactly what this skill is designed to
avoid).

## Prerequisites

- The `socialrobot` MCP server is connected: `hermes mcp add socialrobot https://socialrobot.io/api/mcp --auth oauth`.
  Complete the browser OAuth sign-in. An API key (`Authorization: Bearer` or
  `x-api-key`) works for headless setups. No account yet?
  [Get a free account](https://socialrobot.io).
- The target platforms are linked in the SocialRobot app. The MCP server only
  schedules to accounts already connected there.
- Scopes granted include `publishing:write` and `media:write` (media uploads).

## How to Run

1. Load the source with `read_file` (local file) or `web_extract` (URL).
2. Call `list_connected_accounts` to see which platforms are available.
3. Call `list_resources`. If a post-creation workflow resource is advertised,
   read that advertised URI with `read_resource` for current mechanics (media
   upload, per-platform fields). If none is advertised, continue with the
   connected server's tool schemas and this skill. Do not invent a resource URI.
4. Build the adapted package below, get approval, then create and verify.

## Quick Reference

| Platform | Adapt as |
|----------|----------|
| X, Bluesky | Short hook, link, 1-3 key points, relevant media |
| LinkedIn | Long-form post or article; mentions, geo, poll, visibility options |
| Instagram | Visual first: carousel or image, caption with hashtags, first comment |
| TikTok | Short vertical video; `postMode` decides publish vs inbox draft |
| Pinterest | Pin with title, description, destination link |
| Threads, Mastodon | Conversational take; poll, link attachment, topic tag where offered |
| Facebook | Broad reach post; reel/story/slideshow variants where offered |

## Procedure

1. **Extract and verify the source.** Read the full source, note the core
   message, facts, figures, quotes, and any links. Mark claims that are
   unsupported or expired; do not carry them into posts.
2. **Define the package.** One adapted post per platform, not the same copy
   everywhere. Draft hooks that fit each platform's norms (short for X,
   headline-first for LinkedIn, visual-led for Instagram).
3. **Respect constraints.** Every target has `maxLength` limits in its input
   schema; keep captions inside them. Include alt text for images and media
   references from `get_media_upload_url` uploads before calling `create_post`.
4. **Build platform specifics.** Instagram: carousel slides, first comment,
   hashtags, optional location. LinkedIn: article variant for long content,
   mentions via `linkedin_search_organizations` / `linkedin_search_people_mentions`,
   geo via `linkedin_search_geo_locations`. Pinterest: board ID from
   `pinterest_list_boards`, title and link. TikTok: `privacyLevel` from
   `tiktok_get_creator_info`, `postMode` `DIRECT_POST` or `UPLOAD`.
5. **Get approval, then schedule or draft.** Present the final adapted copy,
   target accounts, media, and timing. A request to repurpose content is not
   approval to publish. Call `create_post` with `SCHEDULE` or `NOW` only after
   the user explicitly approves those four items. Otherwise return the drafts,
   or create `DRAFT` posts when the user wants them saved for review. One
   `create_post` call with multiple targets when the copy is shared; separate
   calls when platforms need different copy (the usual case here).
6. **Verify.** `list_posts` read-back for every created item: scheduled time,
   account, preview, and provider post/job ID. Report status honestly.

## Pitfalls

- Identical copy on every platform. Adaptation is the point of this skill.
- Inventing or embellishing claims the source does not support. Every post
  must trace to a verified source fact.
- Publishing freshly generated copy without explicit approval of the final
  adaptations, accounts, media, and timing.
- Forgetting to upload media before `create_post`; the media reference must
  come from the upload response.
- Mixing timezones. Ask for the user's timezone before picking `SCHEDULE`
  datetimes.
- Claiming "published" when the post is only scheduled or is a TikTok
  `UPLOAD` inbox draft.
- If `list_resources` returns no workflow resource, keep going with tool
  schemas. Do not invent a URI.

## Verification

Every post in the package has platform-adapted copy within its schema limits,
media references from real uploads, and a `list_posts` entry with the scheduled
time, account, and status. All claims in the posts trace back to the source
material. No `SCHEDULE` or `NOW` post was created without explicit approval of
the final adapted copy, accounts, media, and timing.
