"""scripts/check_desktop_design_tokens.py: redesign CSS restating a design value is flagged; token
reads, classic CSS, tokens/ and exempted declarations are not; the ratchet only goes down."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_desktop_design_tokens.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_desktop_design_tokens", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module while the class is built
    spec.loader.exec_module(mod)
    return mod


GUARD = _load()
GATED = ":root[data-shell='portal'] .x {{ {} }}"


def _kinds(css: str, rel: str = "components/chat/status-stack.css") -> list[str]:
    return [f.kind for f in GUARD.file_findings(rel, css)]


@pytest.mark.parametrize(
    ("decl", "kind"),
    [
        ("color: #a22a20;", "raw-color"),
        ("box-shadow: 0 8px 24px rgb(0 0 0 / 0.5);", "raw-color"),
        ("background: white;", "raw-color"),
        ("background: color-mix(in srgb, var(--ui-base) 5%, transparent);", "inline-mix"),
        ("border-color: color-mix(in srgb, var(--portal-brand-fill) 25%, transparent);", "inline-mix"),
        ("border-radius: 6px;", "radius"),
        ("border-top-left-radius: 0.5rem;", "radius"),
        ("font-size: 0.8125rem;", "font-size"),
        ("font: 300 1.875rem/1.1 var(--portal-font-display);", "font-size"),
        ("letter-spacing: 0.06em;", "letter-spacing"),
        ("line-height: 17px;", "line-height"),
        ("transition: background-color 150ms ease;", "duration"),
        ("z-index: 20;", "z-index"),
    ],
)
def test_a_restated_value_in_a_gated_rule_is_flagged(decl, kind):
    assert kind in _kinds(GATED.format(decl))


@pytest.mark.parametrize(
    "decl",
    [
        "color: var(--portal-text-primary);",
        "background: transparent;",
        "border-color: currentColor;",
        "border-radius: var(--portal-radius-card);",
        "border-radius: 50%;",
        "border-radius: 0;",
        "font: 400 var(--portal-type-ui-size)/1.4 var(--portal-font-body);",
        "line-height: 1.4;",
        "letter-spacing: 0;",
        "transition: background-color var(--portal-motion-fast) var(--portal-ease);",
        "transition-duration: 0s;",
        "z-index: 1;",
        "font-family: 'Oswald', var(--dt-font-sans);",
        "grid-template-areas: 'tan red';",
        "background: var(--portal-raw-ink-5);",
    ],
)
def test_token_reads_and_neutral_keywords_pass(decl):
    assert _kinds(GATED.format(decl)) == []


def test_classic_rules_are_not_judged_but_redesign_only_files_are_judged_whole():
    classic = ".card { border-radius: 6px; color: #fff; }"
    assert _kinds(classic, "components/chat/status-stack.css") == []
    assert _kinds(":root.dark .card { border-radius: 6px; }", "components/ui/button.css") == []
    assert sorted(_kinds(classic, "app/chat/sidebar/portal/portal-sidebar.css")) == ["radius", "raw-color"]


@pytest.mark.parametrize(
    "rel",
    ["app/messaging/messaging.css", "app/library/library.css", "app/page-search-shell.css", "app/chat/items/chat-items.css"],
)
def test_stylesheets_only_the_redesign_renders_are_judged_whole(rel):
    assert _kinds(".row { font-size: 0.8125rem; }", rel) == ["font-size"]


def test_the_tokens_folder_is_where_values_live():
    tokens = ":root[data-shell='portal'] { --portal-raw-danger: #a22a20; --portal-radius-card: 4px; }"
    assert _kinds(tokens, "app/redesign/tokens/raw.css") == []
    assert _kinds(tokens, "app/redesign/portal-shell.css") == ["raw-color", "token-literal", "token-literal"]


def test_portal_tokens_outside_tokens_must_alias_a_token():
    css = ":root[data-shell='portal'] { --portal-x-gap: 1.25rem; --portal-x-fill: var(--portal-raw-ink-5); }"
    assert _kinds(css, "app/redesign/portal-shell.css") == ["token-literal"]


def test_token_exempt_marks_one_declaration_or_a_whole_rule():
    before = GATED.format("/* token-exempt: Figma optical offset */ border-radius: 23px; font-size: 1.1rem;")
    assert _kinds(before) == ["font-size"]
    trailing = ":root[data-shell='portal'] .x {\n  border-radius: 23px; /* token-exempt: optical */\n  z-index: 9;\n}"
    assert _kinds(trailing) == ["z-index"]
    rule = "/* token-exempt: hero art crop */\n:root[data-shell='portal'] .art { border-radius: 23px; z-index: 9; }"
    assert _kinds(rule) == []


def test_nested_at_rules_keep_the_gate_and_report_their_line():
    css = "@media (min-width: 40rem) {\n  :root[data-shell='portal'] .x {\n    color: #000;\n  }\n}\n"
    [finding] = GUARD.file_findings("components/chat/status-stack.css", css)
    assert (finding.kind, finding.line) == ("raw-color", 3)


def test_ratchet_fails_growth_and_advises_shrinkage():
    over, under = GUARD.ratchet({"a.css": 3, "b.css": 1, "new.css": 1}, {"a.css": 3, "b.css": 2})
    assert over == ["new.css"]
    assert under == ["b.css"]


def test_undefined_portal_references_are_found_across_css_and_tsx(tmp_path):
    (tmp_path / "tokens.css").write_text(":root[data-shell='portal'] { --portal-radius-card: 4px; }")
    (tmp_path / "a.css").write_text(".x { border-radius: var(--portal-radius-card); color: var(--portal-radius-crad); }")
    (tmp_path / "b.tsx").write_text(
        "const s = { '--portal-sidebar-width': '20rem' }\n"
        "export const C = () => <div className='w-(--portal-sidebar-width) bg-(--portal-nope)' />\n"
    )
    defined, refs = GUARD.references(tmp_path)
    missing = sorted(name for name in refs if name not in defined)
    assert missing == ["--portal-nope", "--portal-radius-crad"]


def test_comments_neither_define_nor_read_a_token(tmp_path):
    (tmp_path / "a.css").write_text(
        "/* var(--portal-gone) was renamed */\n.x { width: var(--portal-sheet-width); height: var(--portal-tile); }"
    )
    (tmp_path / "b.ts").write_text(
        "// Writes --portal-sheet-width for the sheet (see `--portal-tile`).\n"
        "/* --portal-tile: 2rem */\n"
        "const url = 'https://example.com//--portal-x'\n"
        "root.style.setProperty('--portal-band-start', `${start}px`)\n"
    )
    (tmp_path / "c.tsx").write_text(
        "export const C = () => <div style={{ '--portal-tile': '2rem' }} className='[--portal-pane:1px]' />\n"
        "const css = `:root { --portal-skin: ${x}; }` // --portal-sheet-width: 1px\n"
    )
    defined, refs = GUARD.references(tmp_path)
    assert {"--portal-band-start", "--portal-tile", "--portal-pane", "--portal-skin"} <= defined
    assert "--portal-sheet-width" not in defined
    assert sorted(refs) == ["--portal-sheet-width", "--portal-tile"]


def test_strip_comments_keeps_line_numbers_and_strings():
    ts = "a('//x') // gone\nb(`${c /* gone */}//y`)\n/* gone\n */ d"
    blank = " " * len("/* gone */")
    assert GUARD.strip_comments(ts, script=True).split("\n") == [
        "a('//x') " + " " * len("// gone"),
        "b(`${c " + blank + "}//y`)",
        " " * len("/* gone"),
        "    d",
    ]


def test_only_the_page_stage_contract_lays_the_page_column(tmp_path):
    for rel, css in {
        "app/redesign/tokens/space.css": ":root { --portal-column-page: 61.25rem; --w: var(--portal-column-page); }",
        "app/redesign/portal-pages.css": ".page-stage { max-width: var(--portal-column-page); }",
        "app/library/library.css": ".library-stage {\n  max-width: var(--portal-column-page);\n}",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(css)
    _, refs = GUARD.references(tmp_path)
    assert [str(f) for f in GUARD.page_column_findings(refs)] == [
        "app/library/library.css:2: page-column: --portal-column-page"
    ]


def test_only_settings_contracts_lay_the_settings_column(tmp_path):
    for rel, css in {
        "app/redesign/tokens/space.css": ":root { --portal-settings-column: 40rem; --portal-settings-inset: 2rem; }",
        "app/redesign/portal-layout.css": ".x { max-width: var(--portal-settings-column); padding: var(--portal-settings-inset); }",
        "app/settings/global-overviews.css": ".y { margin-inline: calc(-1 * var(--portal-settings-inset)); }",
        "app/settings/custom.css": ".z {\n  max-width: var(--portal-settings-column);\n  margin-inline: calc(-1 * var(--portal-settings-inset));\n}",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(css)
    _, refs = GUARD.references(tmp_path)
    assert [str(f) for f in GUARD.settings_column_findings(refs)] == [
        "app/settings/custom.css:2: settings-column: --portal-settings-column",
        "app/settings/custom.css:3: settings-column: --portal-settings-inset",
    ]


@pytest.mark.parametrize(
    "decl",
    [
        "margin-top: calc(-1 * var(--portal-page-top));",
        "margin: calc(0px - var(--portal-page-top)) 0 0;",
        "margin-block-start: calc(var(--portal-settings-top) * -1);",
        "translate: 0 calc(-1 * var(--portal-page-top));",
        "margin-top: calc(-var(--portal-page-top));",
        "margin-top: -var(--portal-page-top);",
    ],
)
def test_a_row_pulled_into_the_page_top_inset_is_flagged(decl):
    assert _kinds(GATED.format(decl)) == ["page-top"]


def test_hand_rolled_page_column_calc_is_flagged():
    decl = "padding-inline: max(1.5rem, calc((100% - var(--page-content-max-width, 61.25rem)) / 2));"
    assert "page-column-calc" in _kinds(GATED.format(decl))


def test_font_size_and_z_index_calc_hacks_are_flagged():
    assert "font-size" in _kinds(GATED.format("font-size: calc(var(--portal-type-display-lg-size) * 1.2);"))
    assert "z-index" in _kinds(GATED.format("z-index: calc(var(--portal-layer-sheet) + 2);"))
    assert "font-weight" in _kinds(GATED.format("font-weight: 600;"))
    assert "font-weight" not in _kinds(GATED.format("font-weight: var(--portal-weight-semibold);"))


@pytest.mark.parametrize(
    "decl",
    [
        "padding-block: var(--portal-page-top) var(--portal-page-end-space);",
        "margin-top: var(--portal-page-top);",
        # A positive value minus the inset leaves the row below the page top: not a pull.
        "margin-top: calc(100% - var(--portal-page-top));",
        # The settings cards' documented bleed over the column's inline inset.
        "margin-inline: calc(-1 * var(--portal-settings-inset));",
    ],
)
def test_the_page_top_inset_read_as_space_or_an_inline_bleed_passes(decl):
    assert _kinds(GATED.format(decl)) == []


def test_docs_tables_list_dark_and_light_values_per_token(tmp_path):
    (tmp_path / "shape.css").write_text(
        ":root[data-shell='portal'] {\n  /* Cards, tables, menus. */\n  --portal-radius-card: 4px;\n"
        "  --portal-shadow-floating: 0 8px 24px var(--portal-raw-shadow-50);\n}\n"
        ":root[data-shell='portal']:not(.dark) {\n  --portal-shadow-floating: none;\n}\n"
    )
    docs = GUARD.render_docs(tmp_path)
    assert "| `--portal-radius-card` | `4px` | ″ | Cards, tables, menus. |" in docs
    assert "| `--portal-shadow-floating` | `0 8px 24px var(--portal-raw-shadow-50)` | `none` |" in docs
    assert GUARD.docs_block(f"intro\n{docs}\noutro") == docs


def test_docs_read_base_values_from_root_blocks_and_note_conditional_overrides(tmp_path):
    (tmp_path / "space.css").write_text(
        ":root[data-shell='portal'] {\n  /* Page inset. */\n  --page-content-inset: 1.5rem;\n"
        "  --portal-sidebar-action: var(--portal-raw-ink-2);\n}\n"
        "@media (max-width: 639.98px) {\n  :root[data-shell='portal'] {\n    --page-content-inset: 1rem;\n  }\n}\n"
        "@media (hover: none) {\n  html[data-host='browser'][data-shell='portal'] {\n"
        "    --page-content-inset: 2.75rem;\n  }\n}\n"
        ":root.dark[data-shell='portal'] {\n  --portal-sidebar-action: var(--portal-raw-ink-5);\n}\n"
    )
    docs = GUARD.render_docs(tmp_path)
    assert (
        "| `--page-content-inset` | `1.5rem` | ″ | Page inset. `(max-width: 639.98px)`: `1rem`; "
        "`(hover: none)` on `html[data-host='browser'][data-shell='portal']`: `2.75rem`. |"
    ) in docs
    assert "| `--portal-sidebar-action` | `var(--portal-raw-ink-5)` | `var(--portal-raw-ink-2)` |  |" in docs


def test_a_tree_without_the_tokens_folder_has_nothing_to_judge(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(GUARD, "SRC", tmp_path / "apps" / "desktop" / "src")
    monkeypatch.setattr(GUARD, "DESIGN_MD", tmp_path / "apps" / "desktop" / "DESIGN.md")

    assert GUARD.main([]) == 0
    assert "nothing to check" in capsys.readouterr().out


def _structure(css: str, rel: str = "app/agent-settings/agent-settings.css") -> list[str]:
    return [f.kind for f in GUARD.structure_findings(rel, css)]


PORTAL = ":root[data-shell='portal'] "
CARD_ROW = f"{PORTAL}.portal-card > .row"

COMPOSITION_OFFENDERS = [
    ("card-flat-box", f"{CARD_ROW} {{ border-radius: 0; }}"),
    ("card-flat-corner", f"{CARD_ROW} {{ border-radius: 0 var(--portal-radius-card); }}"),
    ("card-inset-surface", f"{CARD_ROW} {{ border-radius: var(--portal-radius-card); background: var(--portal-raw-ink-5); }}"),
    ("card-spacing-literal", f"{CARD_ROW} {{ padding: 8px 0; }}"),
    ("card-pad-one-sided", f"{CARD_ROW} {{ padding-inline: 0 var(--portal-settings-inset); }}"),
    # `.portal-machine-agents` pre-#164862: block padding lands on one edge only.
    ("card-pad-block-one-sided", f"{CARD_ROW} {{ padding-block-end: var(--portal-card-pad-block); }}"),
    ("card-pad-block-one-sided", f"{CARD_ROW} {{ padding-block: 0 var(--portal-card-pad-block); }}"),
    ("field-utility-sniff", f"{PORTAL}.field[class~='border-0'] {{ border-width: 0; }}"),
    ("field-adhoc-radius", f"{PORTAL}[data-slot='input'] {{ border-radius: var(--portal-radius-card); }}"),
    ("field-contract-scattered", f"{PORTAL}[data-slot='input'] {{ border-radius: var(--portal-radius-control); }}"),
    ("field-ghost", f"{PORTAL}[data-slot='input'] {{ border-width: 0; background: transparent; }}"),
    # `:not([data-field='bare'])` excludes the opt-out; it does not grant it.
    ("field-ghost", f"{PORTAL}[data-slot='input']:not([data-field='bare']) {{ border-width: 0; }}"),
    # The 48px/32px full-bleed clip: negative outset plus a literal 100% width.
    ("full-bleed-width", f"{PORTAL}.banner {{ margin-inline: calc(-1 * var(--portal-settings-inset)); width: 100%; }}"),
]

COMPOSITION_CLEAN = [
    # A full-bleed band clips itself to the card corners instead of drawing a box.
    f"{CARD_ROW} {{ margin-inline: calc(-1 * var(--portal-settings-inset)); border-radius: 0; }}",
    f"{CARD_ROW} {{ border-width: 0; background: transparent; border-radius: 0; }}",
    f"{CARD_ROW} {{ padding-block: var(--portal-card-pad-block); }}",
    f"{CARD_ROW} {{ padding-block-start: var(--portal-card-pad-block); padding-block-end: var(--portal-card-pad-block); }}",
    f"{CARD_ROW} {{ padding-block-end: 0; }}",
    f"{CARD_ROW} {{ padding-block: var(--portal-space-tight) var(--portal-card-pad-block); }}",
    f"{PORTAL}.banner {{ margin-inline: calc(-1 * var(--portal-settings-inset)); width: calc(100% + 2 * var(--portal-settings-inset)); }}",
    f"{PORTAL}.banner {{ margin-inline: calc(-1 * var(--portal-settings-inset)); }}",
    f"{PORTAL}.banner {{ width: 100%; }}",
    f"{PORTAL}[data-slot='input'] {{ border-radius: var(--portal-radius-chip); }}",
    f"{PORTAL}[data-field='bare'][data-slot='input'] {{ border-width: 0; background: transparent; }}",
]


@pytest.mark.parametrize(("kind", "css"), COMPOSITION_OFFENDERS, ids=[kind for kind, _css in COMPOSITION_OFFENDERS])
def test_every_composition_rule_catches_its_defect(kind, css):
    assert kind in _structure(css)


@pytest.mark.parametrize("css", COMPOSITION_CLEAN)
def test_composition_rules_accept_their_clean_form(css):
    assert _structure(css) == []


def test_the_field_contract_has_one_source():
    css = f"{PORTAL}[data-slot='input'] {{ border-radius: var(--portal-radius-control); }}"
    assert _structure(css) == ["field-contract-scattered"]
    assert _structure(css, "app/redesign/portal-controls.css") == []


@pytest.mark.parametrize(
    "css",
    [
        # Exact #165125 regression: descendant :has() inside :not() on [data-contrib-shell].
        ":root[data-shell='portal'] [data-contrib-shell]:not(:has([data-slot='global-nav'])) [data-slot='layout-cover'] { margin: 0; }",
        ":root:has([data-active]) .foo { color: red; }",
        ".portal:root:has(.x) { color: red; }",
        "html:has(.modal-open) body { overflow: hidden; }",
        "body:not(:has(.banner)) main { padding: 0; }",
        "[data-slot='layout-cover']:has(.banner) { margin-top: 0; }",
        "[data-slot = 'layout-cover']:has(.nav) { margin-top: 0; }",
        "[data-slot='layout-cover' i]:has(.nav) { margin-top: 0; }",
        "[data-slot~='layout-cover']:has(.nav) { margin-top: 0; }",
        "[data-slot='layout-cover']:has(+ [data-slot='developer-rail'], .bad) { margin: 0; }",
        # Sibling combinator followed by a descendant/child combinator still walks a subtree.
        "[data-slot='layout-cover']:has(+ [data-slot='developer-rail'] .active) { margin: 0; }",
        "[data-slot='layout-cover']:has(+ .rail > .item) { margin: 0; }",
        "[data-slot='aui_thread-viewport']:has(.streaming) { opacity: 1; }",
        "[data-tree-split]:has(> .child) { gap: 0; }",
        ":is([data-contrib-shell], .x):has(.y) { margin: 0; }",
        # CSS nesting attaching &:has(...) onto a root/shell ancestor.
        "[data-contrib-shell] { &:has([data-slot='global-nav']) { margin: 0; } }",
        # Token-exempt comments do not silence the shell performance check.
        "/* token-exempt: optical offset */ body:has(.banner) { margin: 3px; }",
    ],
)
def test_shell_ancestor_has_flags_subtree_scanners(css):
    assert [f.kind for f in GUARD.shell_has_findings("app/redesign/portal-shell.css", css)] == ["shell-ancestor-has"]


@pytest.mark.parametrize(
    "css",
    [
        # Direct single-sibling :has(+ / ~) on layout-cover does not scan descendants.
        ":root[data-shell='portal'] [data-slot='layout-cover']:has(+ [data-slot='developer-rail']) { margin-inline-end: 0; }",
        # Class/attribute/negated references to `body` or `:root` are not shell subjects.
        ".body:has(.badge) { opacity: 1; }",
        "[data-slot='body']:has(.x) { opacity: 1; }",
        ".row:not(body):has(.badge) { opacity: 1; }",
        ":where(:root[data-shell='portal'] .card):has(.icon) { padding: 0; }",
        # :root as an earlier ancestor, :has() scoped to a small descendant leaf control.
        ":root[data-shell='portal'] [data-slot='composer-surface']:has(> .portal-composer-edge) { border: 0; }",
        ":root[data-shell='portal'] .portal-session-item:has(.portal-row-action[data-state='open']) { opacity: 1; }",
        # Static attribute replacement for [data-contrib-shell].
        ":root[data-shell='portal'] [data-contrib-shell][data-auxiliary-window] [data-slot='layout-cover'] { margin: 0; }",
    ],
)
def test_shell_ancestor_has_allows_sibling_and_leaf_selectors(css):
    assert GUARD.shell_has_findings("app/redesign/portal-shell.css", css) == []


@pytest.mark.parametrize(
    "css",
    [
        # The +20 ms/key regression: a negated :has() on the landing surface relating to the dock.
        "[data-chat-landing='true']:where(:not(:has([data-chat-empty-host]:not(:empty)))) [data-slot='composer-dock'] { top: 0; }",
        "[data-slot='composer-dock']:has(.status-row) [data-slot='composer-root'] { margin: 0; }",
        "[data-slot='composer-surface']:has([data-slot='composer-attachments']) ~ .hint { opacity: 0; }",
        ":is([data-redesigned-composer], .x):has(.chip) .row { gap: 0; }",
        "[data-chat-surface] { &:has(.drawer) .dock { gap: 0; } }",
        # A flat child argument still walks the subtree once it descends further.
        "[data-slot='thread']:has(> .viewport .message) .footer { gap: 0; }",
    ],
)
def test_editor_ancestor_has_flags_relations_that_restyle_per_keystroke(css):
    found = GUARD.editor_has_findings("app/chat/chat.css", css)
    assert [f.kind for f in found] == ["editor-ancestor-has"]


@pytest.mark.parametrize(
    "css",
    [
        # The :has() is the subject: only the anchor restyles.
        "[data-slot='composer-surface']:has(> .portal-composer-edge) { border: 0; }",
        "[data-slot='composer-dock']:has(.status-row) { margin: 0; }",
        # Flat arguments, and arguments waiting on a pointer/focus state typing never flips.
        "[data-redesigned-composer]:has(> [data-portal-composer]) [data-slot='composer-status-stack'] > div { gap: 0; }",
        "[data-redesigned-composer]:has([data-slot='composer-surface']:focus-within) .stack { gap: 0; }",
        "[data-pane-shell]:has([data-suppress-pane-reveal]:hover) [data-pane-reveal-trigger] { opacity: 0; }",
        # Anchored on a small element that is not an ancestor of the editor.
        "[data-slot='composer-status-drawer']:has(.stack) ~ [data-slot='composer-root'] { margin: 0; }",
        # An editor ancestor named only inside the argument, or as an earlier plain ancestor.
        ".drawer:has([data-chat-surface]) ~ .root { margin: 0; }",
        "[data-chat-surface] .row:has(.badge) .icon { opacity: 1; }",
    ],
)
def test_editor_ancestor_has_allows_subjects_flat_and_off_ancestor_relations(css):
    assert GUARD.editor_has_findings("app/chat/chat.css", css) == []


def test_tailwind_has_variants_are_flagged_outside_comments():
    tsx = "// group-has-[x]:hidden is banned\nconst c = 'flex group-has-[[data-open]]:hidden'\n"
    found = GUARD.tailwind_has_variant_findings("app/chat/x.tsx", tsx)
    assert [(f.line, f.kind) for f in found] == [(2, "editor-ancestor-has")]


# ── CSS stability guardrails ─────────────────────────────────────────────────────────────────

def _css(tmp_path, rel: str, css: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(css, encoding="utf-8")
    return path


STABILITY_OFFENDERS = [
    ("css-important", ".x { display: block !important; }"),
    ("css-nested-has", ".x:not(:has(.y)) { margin: 0; }"),
    ("css-nested-has", ":root:has(.modal) { overflow: hidden; }"),
    ("css-nested-has", ":root[data-shell='portal']:has(.modal) { overflow: hidden; }"),
    ("css-utility-sniff", ".x[class~='border-0'] { border: 0; }"),
    ("css-utility-sniff", ".x[class*='rounded-'] { border-radius: 0; }"),
    ("css-raw-z-index", ".x { z-index: 10; }"),
]


@pytest.mark.parametrize(("kind", "css"), STABILITY_OFFENDERS, ids=[kind for kind, _css in STABILITY_OFFENDERS])
def test_stability_guardrails_flag_browser_work_footguns(tmp_path, kind, css):
    _css(tmp_path, "app/redesign/portal-shell.css", css)
    assert [f.kind for f in GUARD.stability_findings(tmp_path)] == [kind]


@pytest.mark.parametrize(
    "css",
    [
        # A :has() anchored on a small subject (not root, not nested) only restyles that subject.
        ".x:has(.y) { margin: 0; }",
        ":root[data-shell='portal'] .x:has(.y) { margin: 0; }",
        ".x { z-index: 1; }",
        ".x { z-index: var(--z-modal); }",
        ".x { z-index: -1; }",
        ".x[class='border-0'] { border: 0; }",
        ".x { display: block; }",
    ],
)
def test_stability_guardrails_accept_scoped_and_tokenized_forms(tmp_path, css):
    _css(tmp_path, "app/redesign/portal-shell.css", css)
    assert GUARD.stability_findings(tmp_path) == []


def test_stability_guardrails_judge_classic_stylesheets_but_not_tokens(tmp_path):
    _css(tmp_path, "components/ui/tooltip.css", ".x { display: block !important; }")
    _css(tmp_path, "app/redesign/tokens/raw.css", ".x { display: block !important; }")
    [finding] = GUARD.stability_findings(tmp_path)
    assert (finding.file, finding.kind) == ("components/ui/tooltip.css", "css-important")


def test_stability_exemptions_cover_rules_and_declarations(tmp_path):
    css = """
/* css-stability-exempt: vendor rule kept whole */
.x { display: block !important; z-index: 10; }
.y {
  /* css-stability-exempt: legacy stacking */
  z-index: 10;
  display: block !important; /* css-stability-exempt: intentional */
}
/* css-stability-exempt: classic :has */
.z:not(:has(.y)) { margin: 0; }
.w { z-index: 10; }
"""
    _css(tmp_path, "components/ui/tooltip.css", css)
    [finding] = GUARD.stability_findings(tmp_path)
    assert (finding.kind, finding.line) == ("css-raw-z-index", 11)


def test_a_token_exempt_declaration_is_not_also_a_raw_z_index(tmp_path):
    # portal-page-header.css:520 pins its bar with `token-exempt`; the stability guard must not
    # report the same declaration a second time.
    css = ".x {\n  /* token-exempt: pins above scrolling catalog cards */\n  z-index: 20;\n}\n"
    _css(tmp_path, "app/redesign/portal-page-header.css", css)
    assert GUARD.stability_findings(tmp_path) == []


def test_unclassified_css_fails_unlisted_ungated_stylesheets(tmp_path, monkeypatch):
    monkeypatch.setattr(GUARD, "_SHARED_UNJUDGED_CSS", frozenset({"components/ui/sheet.css"}))
    _css(tmp_path, "app/redesign/portal-shell.css", ".x { color: red; }")  # redesign-only
    _css(tmp_path, "app/chat/stage.css", ".x { color: red; }")  # redesign-only
    _css(tmp_path, "components/legacy.css", ":root[data-shell='portal'] .x { color: red; }")
    _css(tmp_path, "components/ui/sheet.css", ".x { color: red; }")
    _css(tmp_path, "app/new/thing.css", ".x { color: red; }")
    unclassified, stale = GUARD.unclassified_css(tmp_path)
    assert [(f.file, f.kind) for f in unclassified] == [("app/new/thing.css", "unclassified-css")]
    assert stale == []


def test_stale_shared_css_entries_are_reported_after_delete_or_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        GUARD, "_SHARED_UNJUDGED_CSS", frozenset({"components/ui/sheet.css", "gone.css", "now-gated.css"})
    )
    _css(tmp_path, "components/ui/sheet.css", ".x { color: red; }")
    _css(tmp_path, "now-gated.css", ":root[data-shell='portal'] .x { color: red; }")
    unclassified, stale = GUARD.unclassified_css(tmp_path)
    assert unclassified == []
    assert stale == ["gone.css", "now-gated.css"]


def _bare_tree(tmp_path, monkeypatch) -> tuple[Path, Path]:
    src = tmp_path / "src"
    _css(src, "app/redesign/tokens/space.css", ":root[data-shell='portal'] { --portal-gap: 1rem; }\n")
    _css(src, "app/redesign/portal-shell.css", ".x { display: block !important; }\n")
    design = tmp_path / "DESIGN.md"
    design.write_text(f"intro\n{GUARD.DOCS_BEGIN}\n\n{GUARD.DOCS_END}\noutro\n", encoding="utf-8")
    for attr, value in {
        "SRC": src,
        "DESIGN_MD": design,
        "BASELINE": tmp_path / "design.json",
        "STABILITY_BASELINE": tmp_path / "stability.json",
    }.items():
        monkeypatch.setattr(GUARD, attr, value)
    return src, tmp_path / "stability.json"


def test_stability_baseline_ratchets_each_file_and_new_files_start_at_zero(tmp_path, monkeypatch):
    src, baseline = _bare_tree(tmp_path, monkeypatch)
    rc, out = GUARD.run_check(write_stability_baseline=True, write_docs=True)
    assert rc == 0, out
    assert json.loads(baseline.read_text(encoding="utf-8")) == {"files": {"app/redesign/portal-shell.css": 1}}

    rc, out = GUARD.run_check()
    assert rc == 0, out

    _css(src, "app/redesign/portal-shell.css", ".x { display: block; }\n")
    rc, out = GUARD.run_check()
    assert rc == 0, out
    assert "lock it in with --write-stability-baseline" in out

    _css(src, "app/redesign/portal-pages.css", ".y { display: grid !important; }\n")
    rc, out = GUARD.run_check()
    assert rc == 1
    assert "app/redesign/portal-pages.css: 1 CSS-stability findings, baseline 0" in out
