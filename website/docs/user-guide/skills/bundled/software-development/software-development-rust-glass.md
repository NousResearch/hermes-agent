---
title: "Rust Glass — Immediate-mode Rust GUI framework in Liquid Glass style"
sidebar_label: "Rust Glass"
description: "Immediate-mode Rust GUI framework in Liquid Glass style"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Rust Glass

Immediate-mode Rust GUI framework in Liquid Glass style.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/software-development/rust-glass` |
| Version | `0.1.0` |
| Author | MasterKPG (masterkpg), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `rust`, `gui`, `liquid-glass`, `wgpu`, `winit`, `immediate-mode`, `ui-toolkit`, `graphics` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# rust-glass Skill

GPU-rendered GUI toolkit: controls painted as Liquid Glass — refraction,
dispersion, blur, rim light and a colored shadow — all animated on springs.
Immediate-mode API (like egui), rendered with wgpu. Early stage: the guide's
Rust blocks are the spec, compiled by `cargo test`.

## When to Use

- Building a desktop app in Rust with glossy, backdrop-aware controls.
- Choosing between immediate-mode frameworks (rust-glass, egui, iced) for a
  new GUI project.
- Understanding how glass is drawn (backdrop sampling, passes, quality steps)
  or why a panel looks flat.
- Porting a small egui app to Liquid Glass.

## Don't Use For

- Writing the app's business logic or prose — this is a UI toolkit.
- Non-Rust UIs: no bindings are maintained here.
- Design-system token work for a web app (CSS glass is the right tool).
- Releasing the bundled `showcase` binary as a product.

## Prerequisites

- `cargo` (rustup) with Rust **1.90** or newer: `cargo --version`.
- A GPU with **Vulkan, DirectX 12 or Metal** and its driver updated.
- The crate itself: `cargo add rust-glass` (crates.io), or the dev branch:
  `cargo add rust-glass --git https://github.com/MasterKPG/rust-glass --branch dev`.

## How to Run

1. **New app**: `cargo new hello-glass` then `cd hello-glass && cargo add
   rust-glass`, and replace `src/main.rs` with the [Example](#example) below.
   Then `cargo run --release`. Dev builds load system fonts slowly; the
   workspace already sets `opt-level = 3` for dev dependencies.
2. **Try the toolkit**: `git clone https://github.com/MasterKPG/rust-glass`
   then `cargo run --release -p showcase`. Drop an image on the window for a
   wallpaper; `--capture captures` renders every page to PNG headless;
   `--bench FILE` writes frame budgets, and `--compare BASE HEAD` fails on
   regressions over 15 %.
3. **Headless render** (GPU required, no window): `Headless::new(1280, 800,
   1.0)` from `rust_glass::headless`; script input with `settle`/`step` and
   read `h.pixels()` (RGBA). See [Testing without a window](#testing-without-a-window).

## Quick Reference

| Concern | API |
| --- | --- |
| App lifecycle | `App::setup`, `update(&mut self, ctx, &FrameInfo)`, `file_dropped`, `close_requested`, `window_created` |
| Layout primitives | `region(ctx, id, rect, |ui|)` · `Panel::new(id, rect).show(ctx, |ui|)` · `Window::new(title).show(ctx, |ui|)` · `TabBar::new(..).show_at(ctx, id, center)` · `popup`, `modal`, `sheet`, `context_menu` |
| Page chrome | `ScrollArea::new()` / `horizontal` / `both` (`.insets(a, b)`, `.fade_sides(l, r)`, `.height(h)`) · `ui.card`, `section(ui, title, |ui|)` · `ui.padded`, `ui.space`, `ui.separator` |
| Layout flow | `ui.horizontal(...)`, `ui.horizontal_centered`, `ui.horizontal_right`, `ui.grid(cols, size, ...)`, `ui.vertical(w, ...)`, `ui.spacing = n` |
| Buttons | `ui.button`, `ui.prominent_button`, `ui.icon_button`, `ButtonGroup::new([...]).show(ui)`, `SplitButton::new`, `Button::new(...).clear() / .plain() / .tinted(c) / .large()` |
| Values | `ui.slider(&mut f, range)`, `Stepper::new(&mut f, 0..=n)`, `DragValue::new(&mut f).range().suffix(" pt")`, `ui.color_picker(&mut c)` |
| Choices | `ui.toggle(&mut b, label)`, `ui.checkbox`, `ui.radio(&mut i, n, label)`, `ui.segmented(&mut i, &["a", "b"])` |
| Text | `ui.heading / subheading / label / secondary / caption`, `ui.text_edit`, `ui.search_field`, `TextEdit::new(&mut s).hint(...).password()` |
| Status | `ui.progress(v)`, `Gauge::new(v, "Battery").size(80).thickness(8)`, `ui.spinner()`, `ProgressBar::new(v).height(4.0)` |
| Grouping | `section(ui, "Title", |ui| ...)` · `SettingsRow::new("Wi-Fi").icon(Icon::Wifi, c).show(ui, ...)` |
| Overlays | `alert(ctx, id, &mut open, title, text, &buttons)`, `sheet(ctx, id, &mut open, w, h, |ui| ...)`, `Window::new(t).pos(w, h).open(&mut b).show(ctx, |ui| ...)`, `context_menu(ctx, &response, w, |ui| ...)` |
| Drag & drop | `ui.drag_source(id, payload, |ui| ...)`, `ui.drop_zone::<P, _>(id, min_size, |ui| ...)`, `ui.reorder("id", list, |ui, x| ...)`, `ctx.dragged()`, `ctx.drag_over()`, `ctx.take_drop()` |
| Materials | `Material::CLEAR / REGULAR / THICK / LENS / BLOB` + `.tinted(c)` + `.adaptive()`; per panel `Panel::material()`, globally `ctx.theme.{regular,clear,thick,lens,blob}` |
| Animation | `ctx.animate(id, target, Tuning::PRESS / SMOOTH / SNAP)`, springs `step_within`, `ctx.morph(key, view, rect)`, `ctx.request_repaint()`, `ctx.request_repaint_after(dt)` |
| Performance | Large blurred glass draws its inside at half res; a slow GPU lowers `ctx.quality` automatically (`Auto` / `Full` / `Reduced` / `Low`); `RUST_GLASS_FULL_REDRAW=1` forces full redraws |
| Testing | `Headless` (GPU, no window, scripted input) plus `rust_glass::tests::interaction` for built-in widgets |
| Accessibility | AccessKit tree built only when a screen reader listens — name widgets with `ui.ctx.access_label(r.id, "Name")` |

Every widget takes a reference to your data and returns a `Response`
(`clicked()`, `changed()`, `hovered()`, `held`, `double_clicked`): no widget
objects to keep around, no callbacks.

## Procedure

1. **Set up a project** — `cargo new` plus `cargo add rust-glass`. Check:
   `cargo build` succeeds and the example runs in `release`.
2. **Give the glass a backdrop.** Glass bends nothing without something
   behind it: add `ctx.background().gradient(...)` or scrolling content
   before the panels.
3. **Place content under the glass.** Put page content in a `region()`; float
   controls in `Panel` / `Window` above it.
4. **Pick materials per control.** `CLEAR` over photos, `THICK` for menus,
   `LENS` for lifted thumbs, `BLOB` for the tab bar selection. Check against
   the lab pages in the showcase (`preview/lab-*.jpg`).
5. **Wire widgets.** Widget state lives in your struct, not in the widget
   itself. Give changing widgets stable ids, or their state slides along.
6. **Add motion.** Springs (`ctx.animate`) settle identically at any frame
   rate, and glass `Liquidity` keeps active panels feeling alive.
7. **Test headless** on CI: `Headless` renders identical pixels on every
   machine at `Quality::Full`; use
   `set_half_resolution(false)` to disable the half-res blur.
8. **Read the spec.** The crate `GUIDE.md` is authoritative — every Rust
   block compiles under `cargo test`. `ROADMAP.md` / `TODO.md` hold plans.

## Example

```rust
use rust_glass::prelude::*;

struct Hello {
    volume: f32,
    wifi: bool,
}

impl App for Hello {
    fn update(&mut self, ctx: &mut Context, _: &FrameInfo) {
        // Glass needs something behind it to bend.
        let screen = ctx.screen;
        ctx.background().gradient(screen.expand(64.0), 0.0, Color::INDIGO, Color::ORANGE, vec2(0.5, 0.5));

        let panel = Rect::from_center_size(screen.center(), vec2(360.0, 220.0));
        Panel::new("main", panel).padding(22.0).show(ctx, |ui| {
            ui.heading("Hello");
            ui.slider(&mut self.volume, 0.0..=1.0);
            ui.toggle(&mut self.wifi, "Wi-Fi");
            if ui.prominent_button("Reset").clicked() {
                self.volume = 0.5;
            }
        });
    }
}

fn main() -> Result<(), String> {
    run(Options::default(), Hello { volume: 0.3, wifi: true })
}
```

## Pitfalls

| Symptom | Cause / fix |
| --- | --- |
| Glass is a flat gray sheet | Nothing behind it — add an image, a gradient, or scrolling content. |
| Glass near the window border looks wrong | The scene is larger than the window: extend the backdrop with `ctx.screen.expand(64.0)`. |
| Menu stays open after picking an item | Close it: `ui.ctx.set_popup(menu.id, false)` (or drive the `&mut bool` of the overlay). |
| Dialog disappears without animating | Called only while open — call every frame and let the `bool` decide. |
| Animation stops halfway | Nothing asked for the next frame: `ctx.animate` or `ctx.request_repaint()`. |
| Old page visible one frame after a click | The page is drawn before the control that changed it: `ctx.request_relayout()`. |
| Stuff lingers on screen | `RUST_GLASS_FULL_REDRAW=1` reveals whether the drawn region missed it. |
| Shadow vanishes on a slow machine | Quality stepped down to keep up: `ctx.quality = Quality::Full`. |
| A control is read by a screen reader without a name | `ui.ctx.access_label(response.id, "Name")`. |
| A dragged item jumps to another | The `drag_source` id followed position — use the item's own key. |
| `run` errors about the adapter or surface | No Vulkan / DX12 / Metal adapter, or the window cannot be drawn to: update the driver. |

## Verification

1. `cargo test` in `crates/rust-glass` (the guide's examples are compiled
   there); `cargo build --release -p showcase` succeeds.
2. Headless render: `cargo run --release -p showcase -- --capture /tmp/c`
   produces PNGs with no window needed.
3. Read the guide's Rust blocks from `cargo test` output — everything there
   is compiled, not aspirational.
4. `cargo fmt --check` passes on the crate sources.

---

### References

- Guide (complete API spec; every Rust block compiled by `cargo test`):
  `https://github.com/MasterKPG/rust-glass/blob/main/crates/rust-glass/GUIDE.md`
- API reference: `https://docs.rs/rust-glass`
- Showcase source:
  `https://github.com/MasterKPG/rust-glass/tree/main/examples/showcase`
- Plans: `https://github.com/MasterKPG/rust-glass/blob/main/ROADMAP.md`,
  `TODO.md` (contributions are not open)
