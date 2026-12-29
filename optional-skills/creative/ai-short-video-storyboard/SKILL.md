---
name: ai-short-video-storyboard
description: "Plan AI short videos: hook, storyboard, prompts, edit list."
version: 0.1.0
author: Hans Lin (hansai-art), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [video, short-form, storyboard, social-media, creative, zh-tw]
    category: creative
    related_skills: [ai-presenter-video, social-media-content-calendar, kanban-video-orchestrator, hyperframes]
---

# AI Short Video Storyboard

Turn a topic, product, or brief into a shootable/generatable short-video
plan: hook, script beats, a shot-by-shot storyboard, generation prompts
per shot, and an edit checklist. This skill owns *planning*; generation
and rendering belong to the tools/skills actually available in the
session (image/video generation, TTS, ffmpeg, ai-presenter-video).
Never claim a clip was generated or published unless a tool did it.

Built from professional practice teaching AI short-video production to
SMBs (85 enterprises in a TAITRA program): most failed AI shorts fail
at the hook and the shot list, not at the model.

## When to Use

- "Plan a 30-second short about X for Reels / Shorts / TikTok / LINE VOOM."
- "Turn this product / article / event into a short-video script and storyboard."
- "Write generation prompts for each shot of this short."
- "Review my short-video plan before I generate anything."

Don't use for: multi-week campaign calendars (social-media-content-calendar),
presenter/avatar production pipelines (ai-presenter-video), or long-form
video (>3 min) structure.

## Procedure

### 1. Lock the brief (5 lines, no more)

Record: platform, duration, audience, one message, one CTA.
Defaults when unspecified: vertical 9:16 (1080×1920), 30 s, captions
burned in, hook in first 2 seconds. Taiwan platform notes:

| Platform | Sweet spot | Notes |
|---|---|---|
| IG Reels / FB Reels | 15–45 s | Cover frame matters; caption text outside safe zones |
| YouTube Shorts | 30–58 s | Title carries search keywords; loop-friendly endings work |
| TikTok | 21–45 s | First frame = thumbnail; trends decay in days |
| LINE VOOM | 15–30 s | Older audience skew; larger captions, slower cuts |

Done when the brief fits in five lines and the CTA is a single action.

### 2. Write three hooks, pick one

A hook is a promise + tension in ≤2 seconds, spoken AND on screen.
Generate three angles: pain （痛點）, curiosity （反差/懸念）, proof （數字/結果）.
Example (topic: 台灣小吃店導入 AI 點餐）:

- Pain: 「客人排到門口，你還在手寫單？」
- Curiosity: 「這家麵店沒有店員，翻桌率卻變兩倍。」
- Proof: 「用 AI 點餐 30 天，出餐時間少了 40%。」

Reject hooks that need context, start with a logo/greeting, or promise
what the video does not show. Done when one hook survives the
"sound-off, thumb-stopping" test: readable muted, in one glance.

### 3. Beat sheet (structure by duration)

- 15 s: Hook (0–2) → Demo/proof (2–12) → CTA (12–15)
- 30 s: Hook (0–2) → Problem (2–7) → Turn/demo (7–22) → Proof (22–27) → CTA (27–30)
- 60 s: Hook (0–3) → Problem (3–12) → Story/demo (12–45) → Proof (45–55) → CTA (55–60)

One idea per beat. If a beat needs "and also", split the video.
Narration budget: Mandarin ≈ 4–5 characters/second at natural pace;
a 30 s short carries ~120–150 characters of voiceover. Count characters
before storyboarding; overlong scripts are the #1 rework cause.

### 4. Storyboard table (the deliverable)

One row per shot, 2–5 seconds each:

| # | Time | Visual | Narration / on-screen text | Generation prompt | Audio |
|---|---|---|---|---|---|
| 1 | 0–2s | Close-up: paper order slips piling up, queue blurred behind | 「客人排到門口，你還在手寫單？」 | vertical 9:16, close-up of handwritten order slips stacking on a Taiwanese noodle-shop counter, shallow depth of field, warm tungsten light, photorealistic, slight handheld shake | VO + kitchen ambience |
| 2 | 2–7s | Owner taps tablet; order flies to kitchen display | 「掃碼點餐，訂單直接進廚房。」 | over-shoulder shot, hand tapping a tablet POS, order ticket animating to kitchen screen, bright clean light, photorealistic | VO + UI tap SFX |

Rules: every row must be generatable or shootable as written (one
action, one camera move); keep character/product descriptions identical
across rows for visual consistency; mark rows that need real footage
（實拍） vs AI generation （生成） vs screen recording （螢幕錄影）.
Done when total row durations sum to the target duration ±2 s.

### 5. Generation prompts per shot

Write prompts in English (models follow it more reliably), structure:
`[shot size + subject + action], [setting], [lighting], [style],
[aspect ratio], [camera movement]`. Add a negative list where the tool
supports it (extra fingers, warped text, logos). Never put readable
brand text in generated frames — add text in editing. For consistency,
reuse a fixed descriptor block for recurring characters/products and
say so in the plan. If a shot cannot be generated reliably (hands
counting money, exact UI), redesign the shot instead of retrying
forever: cutaway, over-shoulder, or screen recording.

### 6. Edit checklist

- Captions: burned-in, ≤14 Mandarin characters per line, high contrast,
  inside platform safe zones (keep clear of bottom 20% UI overlay).
- First frame works as cover; last frame loops or lands the CTA.
- Music licensed for commercial use; VO loudness consistent; no clipped peaks.
- Export: 1080×1920, H.264, plus a caption-free master for re-versioning.
- Fact check: every number/claim in narration has a source the user owns.
- Rights: generated likenesses/voices only with the person's consent;
  label AI-generated content where the platform requires it.

Done when the checklist passes on the exported file, not the timeline.

## Pitfalls

- Starting with branding/greetings — viewers leave before the hook.
- Script first, duration never counted — count characters (step 3).
- One mega-prompt for the whole video — generate per shot, edit together.
- Readable text inside generated frames — it warps; add in post.
- Copy-pasting one cut to every platform — re-cut hook/cover/captions per platform.
- Promising results in the hook that the demo never shows.

## Verification

Deliver: brief (5 lines), chosen hook + two rejects, beat sheet,
storyboard table with summed durations, per-shot prompts, edit
checklist. State explicitly what was planned vs generated vs published.
