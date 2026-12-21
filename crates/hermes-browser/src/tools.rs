//! Hermes browser and desktop tool adapters.

#![allow(clippy::unnecessary_literal_bound)]

use std::sync::Arc;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use url::Url;

use crate::cdp::{
    BrowserContextRegistry, CDP_CLOSE_TIMEOUT, dom_snapshot_untruncated, truncate_chars_checked,
};
use crate::run_steps::{
    BatchStep, LeaseFence, MAX_BATCH_STEPS, SessionLeaseFence, StepBatch, StepDispatcher,
    StepErrorKind, StepVerdict, run_steps as execute_steps,
};
use crate::{
    BrowserSessionManager, BrowserUrlPolicy, CdpConfig, CdpTransport, DEFAULT_MAX_PAYLOAD_BYTES,
    DialogState, MAX_DOM_SNAPSHOT_CHARS, VaultPreviewRedactor, Viewport,
};

const DEFAULT_TAB: &str = "main";
const DEFAULT_SNAPSHOT_CHARS: usize = 64 * 1024;
const MAX_SELECTOR_CHARS: usize = 4 * 1024;
const MAX_EXPRESSION_BYTES: usize = MAX_DOM_SNAPSHOT_CHARS;
const MAX_PROMPT_BYTES: usize = 64 * 1024;
const MAX_ANNOTATION_CHARS: usize = 4 * 1024;
const MAX_SCROLL_DELTA: f64 = 10_000.0;
/// Redaction-growth headroom above the four-bytes-per-character raw DOM bound.
const RAW_DOM_HEADROOM_BYTES: usize = 64 * 1024;
/// Absolute raw DOM read ceiling matching the largest accepted `max_chars`.
const MAX_RAW_DOM_SNAPSHOT_BYTES: usize = MAX_DOM_SNAPSHOT_CHARS * 4 + 65_536;
/// Largest base64 screenshot payload accepted into model-visible output.
const MAX_SCREENSHOT_BASE64_BYTES: usize = DEFAULT_MAX_PAYLOAD_BYTES;

/// Hard pre-redaction read cap, in bytes, for the raw DOM HTML behind one
/// snapshot of at most `max_chars` characters.
///
/// Sized at four bytes per requested character (UTF-8 worst case) plus
/// [`RAW_DOM_HEADROOM_BYTES`] of redaction-growth headroom, and never above
/// [`MAX_RAW_DOM_SNAPSHOT_BYTES`]. DOMs larger than this are rejected before
/// any redaction scan or truncation clone, so a secret straddling `max_chars`
/// still redacts in full whenever a snapshot is accepted at all.
const fn raw_dom_snapshot_bytes(max_chars: usize) -> usize {
    let scaled = max_chars
        .saturating_mul(4)
        .saturating_add(RAW_DOM_HEADROOM_BYTES);
    if scaled < MAX_RAW_DOM_SNAPSHOT_BYTES {
        scaled
    } else {
        MAX_RAW_DOM_SNAPSHOT_BYTES
    }
}

/// Model-facing browser automation over named, session-scoped CDP transports.
#[derive(Debug, Clone)]
pub struct BrowserTool {
    sessions: Arc<BrowserSessionManager>,
    policy: BrowserUrlPolicy,
    redactor: VaultPreviewRedactor,
    cdp_config: Option<CdpConfig>,
    contexts: Arc<BrowserContextRegistry>,
}

impl BrowserTool {
    /// Construct a browser tool with explicit session and navigation policies.
    ///
    /// Tabs must be registered through [`BrowserSessionManager::open_session`];
    /// actions targeting an unregistered tab fail with [`HermesError::NotFound`].
    #[must_use]
    pub fn new(sessions: Arc<BrowserSessionManager>, policy: BrowserUrlPolicy) -> Self {
        Self {
            sessions,
            policy,
            redactor: VaultPreviewRedactor::new(),
            cdp_config: None,
            contexts: Arc::new(BrowserContextRegistry::default()),
        }
    }

    /// Construct a browser tool which can lazily open CDP tabs itself.
    ///
    /// When an action targets a tab that is not open yet, the tool opens an
    /// isolated incognito browser context per `session_id` and a dedicated
    /// attached target per `(session_id, tab)` with `Fetch` interception
    /// bound to `policy`.
    #[must_use]
    pub fn with_cdp_config(
        sessions: Arc<BrowserSessionManager>,
        policy: BrowserUrlPolicy,
        cdp_config: CdpConfig,
    ) -> Self {
        Self {
            sessions,
            policy,
            redactor: VaultPreviewRedactor::new(),
            cdp_config: Some(cdp_config),
            contexts: Arc::new(BrowserContextRegistry::default()),
        }
    }

    /// Add values which must always be removed from model-visible results.
    #[must_use]
    pub fn with_redactor(mut self, redactor: VaultPreviewRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Return the shared tab registry for transport injection and lifecycle management.
    #[must_use]
    pub const fn sessions(&self) -> &Arc<BrowserSessionManager> {
        &self.sessions
    }

    /// Return the navigation policy applied before every `Page.navigate` call.
    #[must_use]
    pub const fn policy(&self) -> &BrowserUrlPolicy {
        &self.policy
    }

    /// Return the transport for `tab`, lazily connecting when it is not open.
    ///
    /// With no configured [`CdpConfig`] this behaves exactly like
    /// [`BrowserSessionManager::transport`] and fails with
    /// [`HermesError::NotFound`] for unregistered tabs. With a configured
    /// endpoint, a missing or expired tab triggers one
    /// [`CdpClient::connect`] and the fresh transport is registered under
    /// the requested name before being returned.
    async fn ensure_transport(
        &self,
        session_id: &str,
        tab: &str,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        if let Ok(transport) = self.sessions.transport(session_id, tab).await {
            return Ok(transport);
        }
        let Some(config) = self.cdp_config.clone() else {
            return Err(HermesError::NotFound(format!(
                "browser tab '{tab}' does not exist in session '{session_id}' and no CDP endpoint is configured"
            )));
        };
        let transport = self
            .contexts
            .open_tab(
                session_id,
                &config,
                &self.policy,
                Some(self.sessions.dialog_registry()),
            )
            .await?;
        match self
            .sessions
            .open_session(session_id, tab, Arc::clone(&transport))
            .await
        {
            Ok(_) => Ok(transport),
            Err(error) => {
                // A concurrent action may have registered this tab first; prefer its transport.
                let existing = self.sessions.transport(session_id, tab).await;
                let _ = tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close()).await;
                match existing {
                    Ok(existing) => Ok(existing),
                    Err(_) => Err(error),
                }
            }
        }
    }

    async fn execute_action(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        if let Err(error) = self.sessions.cleanup_expired().await {
            tracing::warn!(%error, "expired browser session cleanup failed");
        }
        match action {
            "open" => self.open(args, ctx).await,
            "navigate" => self.navigate(args, ctx).await,
            "snapshot" => self.snapshot(args, ctx).await,
            "screenshot" => self.screenshot(args, ctx).await,
            "click" => self.click(args, ctx).await,
            "type" => self.type_text(args, ctx).await,
            "evaluate" => self.evaluate(args, ctx).await,
            "dialog" => self.dialog(args, ctx).await,
            "tabs" => self.tabs(args, ctx).await,
            "close" => self.close(args, ctx).await,
            other => Err(HermesError::Validation(format!(
                "unknown browser action '{other}'; expected open, navigate, snapshot, screenshot, click, type, evaluate, dialog, tabs, or close"
            ))),
        }
    }

    /// Open one CDP-backed tab using the operator-configured endpoint.
    ///
    /// Untrusted caller-supplied endpoints are deliberately rejected so a
    /// prompt-injected model cannot redirect CDP discovery to arbitrary local
    /// or external hosts. Re-opening an already-live tab is idempotent and
    /// never opens a second connection.
    async fn open(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab"])?;
        let tab = tab_name(args)?;
        let session_id = ctx.session_id.as_str();
        if self.sessions.transport(session_id, &tab).await.is_ok() {
            return self.redacted_output(
                json!({
                    "action": "open",
                    "session_id": session_id,
                    "tab": tab,
                    "opened": false,
                }),
                ctx,
            );
        }
        let config = self.cdp_config.clone().ok_or_else(|| {
            HermesError::Validation(
                "browser tool has no operator-configured CDP endpoint".to_owned(),
            )
        })?;
        let transport = self
            .contexts
            .open_tab(
                session_id,
                &config,
                &self.policy,
                Some(self.sessions.dialog_registry()),
            )
            .await?;
        let opened = match self
            .sessions
            .open_session(session_id, &tab, Arc::clone(&transport))
            .await
        {
            Ok(_) => true,
            Err(error) => {
                // A concurrent action may have registered this tab first; prefer its transport.
                let existing = self.sessions.transport(session_id, &tab).await;
                let _ = tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close()).await;
                if existing.is_err() {
                    return Err(error);
                }
                false
            }
        };
        self.redacted_output(
            json!({
                "action": "open",
                "session_id": session_id,
                "tab": tab,
                "opened": opened,
                "endpoint": redacted_endpoint(&config.endpoint),
            }),
            ctx,
        )
    }

    async fn navigate(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "url"])?;
        let tab = tab_name(args)?;
        let url = required_string(args, "url")?;
        let checked = self.policy.resolve_and_validate_url(url).await?;
        let session_id = ctx.session_id.as_str();
        let transport = self.ensure_transport(session_id, &tab).await?;
        let response = transport.navigate(checked.as_str()).await?;
        let title = response
            .get("title")
            .and_then(Value::as_str)
            .map(str::to_owned);
        self.sessions
            .record_navigation(session_id, &tab, checked.as_str(), title.clone())
            .await?;
        self.redacted_output(
            json!({
                "action": "navigate",
                "session_id": session_id,
                "tab": tab,
                "url": checked.as_str(),
                "title": title,
                "response": response,
            }),
            ctx,
        )
    }

    async fn snapshot(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "max_chars"])?;
        let tab = tab_name(args)?;
        let max_chars = optional_usize(args, "max_chars")?.unwrap_or(DEFAULT_SNAPSHOT_CHARS);
        if max_chars == 0 || max_chars > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(format!(
                "'max_chars' must be between 1 and {MAX_DOM_SNAPSHOT_CHARS}"
            )));
        }
        let transport = self.ensure_transport(ctx.session_id.as_str(), &tab).await?;
        // Redact before truncating so neither caller-controlled `max_chars` nor
        // `MAX_DOM_SNAPSHOT_CHARS` can slice a secret mid-value and bypass matching.
        // The raw read is capped first so a multi-megabyte DOM bomb is rejected
        // before the redaction scan or any truncation clone can allocate.
        let raw_html =
            dom_snapshot_untruncated(transport.as_ref(), raw_dom_snapshot_bytes(max_chars)).await?;
        let redacted_html = self.redactor.redact_with_scope(&raw_html, &ctx.secrets);
        let (html, truncated) = truncate_chars_checked(&redacted_html, max_chars);
        let session_id = self
            .redactor
            .redact_with_scope(ctx.session_id.as_str(), &ctx.secrets);
        let tab = self.redactor.redact_with_scope(&tab, &ctx.secrets);
        finish_tool_output(json!({
            "action": "snapshot",
            "session_id": session_id,
            "tab": tab,
            "html": html,
            "max_chars": max_chars,
            "truncated": truncated,
        }))
    }

    async fn screenshot(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "full_page"])?;
        let tab = tab_name(args)?;
        let full_page = optional_bool(args, "full_page")?.unwrap_or(false);
        let image_base64 = self
            .ensure_transport(ctx.session_id.as_str(), &tab)
            .await?
            .screenshot_png_base64(full_page)
            .await?;
        screenshot_output(
            "screenshot",
            Some((ctx.session_id.as_str(), tab.as_str())),
            image_base64,
            full_page,
            &self.redactor,
            ctx,
        )
    }

    async fn click(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "selector", "x", "y"])?;
        let tab = tab_name(args)?;
        let selector = args.get("selector").filter(|value| !value.is_null());
        if selector.is_some() && (args.get("x").is_some() || args.get("y").is_some()) {
            return Err(HermesError::Validation(
                "browser click accepts either 'selector' or 'x' and 'y', not both".to_owned(),
            ));
        }
        let session_id = ctx.session_id.as_str();
        let transport = self.ensure_transport(session_id, &tab).await?;
        let info = self.sessions.info(session_id, &tab).await?;
        let target = if let Some(selector) = selector {
            let selector = selector
                .as_str()
                .map(str::trim)
                .filter(|selector| !selector.is_empty())
                .ok_or_else(|| {
                    HermesError::Validation("'selector' must be a non-empty string".to_owned())
                })?;
            if selector.chars().count() > MAX_SELECTOR_CHARS {
                return Err(HermesError::Validation(format!(
                    "CSS selector exceeds {MAX_SELECTOR_CHARS} characters"
                )));
            }
            transport.click_selector(selector).await?;
            json!({"selector": selector})
        } else {
            let x = required_f64(args, "x")?;
            let y = required_f64(args, "y")?;
            ensure_in_viewport(info.viewport, x, y)?;
            transport.click(x, y).await?;
            json!({"x": x, "y": y})
        };
        self.redacted_output(
            json!({
                "action": "click",
                "session_id": session_id,
                "tab": tab,
                "target": target,
            }),
            ctx,
        )
    }

    async fn type_text(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "text"])?;
        let tab = tab_name(args)?;
        let text = required_text(args, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.ensure_transport(ctx.session_id.as_str(), &tab)
            .await?
            .type_text(text)
            .await?;
        self.redacted_output(
            json!({
                "action": "type",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "characters": text.chars().count(),
            }),
            ctx,
        )
    }

    async fn evaluate(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "expression"])?;
        let tab = tab_name(args)?;
        let expression = required_text(args, "expression", MAX_EXPRESSION_BYTES)?;
        if expression.trim().is_empty() {
            return Err(HermesError::Validation(
                "'expression' must not be empty".to_owned(),
            ));
        }
        let response = self
            .ensure_transport(ctx.session_id.as_str(), &tab)
            .await?
            .evaluate_js(expression)
            .await?;
        self.redacted_output(
            json!({
                "action": "evaluate",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "response": response,
            }),
            ctx,
        )
    }

    async fn dialog(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "accept", "prompt_text"])?;
        let tab = tab_name(args)?;
        let accept = optional_bool(args, "accept")?.unwrap_or(true);
        let prompt_text = match args.get("prompt_text") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.len() <= MAX_PROMPT_BYTES => Some(text.as_str()),
            Some(Value::String(_)) => {
                return Err(HermesError::Validation(format!(
                    "'prompt_text' exceeds {MAX_PROMPT_BYTES} bytes"
                )));
            }
            Some(_) => {
                return Err(HermesError::Validation(
                    "'prompt_text' must be a string".to_owned(),
                ));
            }
        };
        if !accept && prompt_text.is_some() {
            return Err(HermesError::Validation(
                "'prompt_text' is only valid when accepting a dialog".to_owned(),
            ));
        }
        let session_id = ctx.session_id.as_str();
        self.ensure_transport(session_id, &tab)
            .await?
            .handle_dialog(accept, prompt_text)
            .await?;
        self.sessions
            .set_dialog(session_id, &tab, DialogState::default())
            .await?;
        self.redacted_output(
            json!({
                "action": "dialog",
                "session_id": session_id,
                "tab": tab,
                "accepted": accept,
                "open": false,
            }),
            ctx,
        )
    }

    async fn tabs(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action"])?;
        let session_id = ctx.session_id.as_str();
        let tabs = self.sessions.list_sessions(session_id).await;
        self.redacted_output(
            json!({
                "action": "tabs",
                "session_id": session_id,
                "count": tabs.len(),
                "tabs": tabs,
            }),
            ctx,
        )
    }

    async fn close(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab"])?;
        let tab = tab_name(args)?;
        let session_id = ctx.session_id.as_str();
        let closed = self.sessions.close_session(session_id, &tab).await?;
        self.redacted_output(
            json!({
                "action": "close",
                "session_id": session_id,
                "tab": tab,
                "closed": closed,
            }),
            ctx,
        )
    }

    fn redacted_output(&self, value: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        redacted_output(value, &self.redactor, &ctx.secrets)
    }
}

#[async_trait]
impl Tool for BrowserTool {
    fn name(&self) -> &str {
        "browser"
    }

    fn description(&self) -> &str {
        "Navigate and inspect policy-approved web pages through session-scoped Chrome DevTools Protocol tabs."
    }

    fn toolset(&self) -> &str {
        "browser"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["open", "navigate", "snapshot", "screenshot", "click", "type", "evaluate", "dialog", "tabs", "close"]
                },
                "tab": {"type": "string", "default": DEFAULT_TAB},
                "url": {"type": "string", "description": "Absolute HTTP(S) URL or about:blank for navigate."},
                "max_chars": {"type": "integer", "minimum": 1, "maximum": MAX_DOM_SNAPSHOT_CHARS},
                "full_page": {"type": "boolean", "default": false},
                "selector": {"type": "string", "description": "CSS selector, mutually exclusive with coordinates."},
                "x": {"type": "number", "minimum": 0},
                "y": {"type": "number", "minimum": 0},
                "text": {"type": "string", "maxLength": MAX_DOM_SNAPSHOT_CHARS},
                "expression": {"type": "string", "description": "JavaScript evaluated with promises awaited."},
                "accept": {"type": "boolean", "default": true},
                "prompt_text": {"type": "string", "maxLength": MAX_PROMPT_BYTES}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match self.execute_validated(&args, ctx).await {
            Ok(result) => Ok(result),
            Err(error) => Err(redact_browser_error(&self.redactor, &ctx.secrets, error)),
        }
    }
}

impl BrowserTool {
    /// Validate and dispatch one action; [`BrowserTool::execute`] redacts every
    /// propagated error.
    async fn execute_validated(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_object(args)?;
        let action = required_string(args, "action")?;
        self.execute_action(action, args, ctx).await
    }
}

/// Mouse button used by [`DesktopBackend::click`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    /// Primary or left mouse button.
    Left,
    /// Secondary or right mouse button.
    Right,
}

impl MouseButton {
    /// Return the CDP wire name for this button.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// Object-safe desktop primitives implemented without privileged host commands.
#[async_trait]
pub trait DesktopBackend: Send + Sync {
    /// Move the pointer to a viewport coordinate.
    async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()>;

    /// Click a mouse button, using click count two for a double click.
    async fn click(&self, x: f64, y: f64, button: MouseButton, click_count: u8)
    -> HermesResult<()>;

    /// Insert Unicode text into the focused element.
    async fn type_text(&self, text: &str) -> HermesResult<()>;

    /// Press and release one named key or Unicode character.
    async fn key(&self, key: &str) -> HermesResult<()>;

    /// Scroll at a viewport coordinate using CSS-pixel wheel deltas.
    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()>;

    /// Capture a PNG screenshot as base64 without a data-URL prefix.
    async fn screenshot(&self, full_page: bool) -> HermesResult<String>;

    /// Capture a PNG preview with a temporary textual annotation.
    async fn annotate_preview(&self, annotation: &str, full_page: bool) -> HermesResult<String>;

    /// Return and clear the verdict for the most recent input action.
    ///
    /// Defaults to [`StepVerdict::Ok`] so existing backends retain their
    /// behavior. Backends with independent effect checks may override this.
    fn take_last_verdict(&self) -> StepVerdict {
        StepVerdict::Ok
    }
}

/// Headless desktop backend implemented directly with CDP input and page methods.
#[derive(Clone)]
pub struct BrowserDesktopBackend {
    transport: Arc<dyn CdpTransport>,
    viewport: Option<Viewport>,
}

impl BrowserDesktopBackend {
    /// Wrap an existing real or mock CDP transport.
    ///
    /// Coordinates are validated for finiteness and non-negativity but are not
    /// bounded by an upper viewport; use [`Self::with_viewport`] to also refuse
    /// coordinates outside a known viewport.
    #[must_use]
    pub fn new(transport: Arc<dyn CdpTransport>) -> Self {
        Self {
            transport,
            viewport: None,
        }
    }

    /// Wrap an existing real or mock CDP transport and refuse coordinates
    /// outside `viewport`.
    ///
    /// Pointer and scroll coordinates are additionally bounded by the
    /// viewport's upper bounds so direct backend callers cannot dispatch input
    /// events far outside the rendered surface.
    #[must_use]
    pub fn with_viewport(transport: Arc<dyn CdpTransport>, viewport: Viewport) -> Self {
        Self {
            transport,
            viewport: Some(viewport),
        }
    }

    /// Return the underlying transport.
    #[must_use]
    pub const fn transport(&self) -> &Arc<dyn CdpTransport> {
        &self.transport
    }

    /// Refuse coordinates outside the configured upper viewport bounds.
    fn ensure_within_viewport(&self, x: f64, y: f64) -> HermesResult<()> {
        match self.viewport {
            Some(viewport) => ensure_in_viewport(viewport, x, y),
            None => Ok(()),
        }
    }
}

impl std::fmt::Debug for BrowserDesktopBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserDesktopBackend")
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl DesktopBackend for BrowserDesktopBackend {
    async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()> {
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        self.transport
            .command(
                "Input.dispatchMouseEvent",
                json!({"type": "mouseMoved", "x": x, "y": y}),
            )
            .await?;
        Ok(())
    }

    async fn click(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
    ) -> HermesResult<()> {
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        if !(1..=2).contains(&click_count) {
            return Err(HermesError::Validation(
                "desktop click count must be one or two".to_owned(),
            ));
        }
        for count in 1..=click_count {
            for event_type in ["mousePressed", "mouseReleased"] {
                self.transport
                    .command(
                        "Input.dispatchMouseEvent",
                        json!({
                            "type": event_type,
                            "x": x,
                            "y": y,
                            "button": button.as_str(),
                            "clickCount": count,
                        }),
                    )
                    .await?;
            }
        }
        Ok(())
    }

    async fn type_text(&self, text: &str) -> HermesResult<()> {
        required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.transport.type_text(text).await
    }

    async fn key(&self, key: &str) -> HermesResult<()> {
        let key = KeyStroke::parse(key)?;
        let down_type = if key.text.is_some() {
            "keyDown"
        } else {
            "rawKeyDown"
        };
        let mut down = json!({
            "type": down_type,
            "key": key.key.as_str(),
            "code": key.code.as_str(),
            "windowsVirtualKeyCode": key.virtual_code,
            "nativeVirtualKeyCode": key.virtual_code,
        });
        if let Some(text) = key.text.as_deref() {
            down["text"] = Value::String(text.to_owned());
            down["unmodifiedText"] = Value::String(text.to_owned());
        }
        self.transport
            .command("Input.dispatchKeyEvent", down)
            .await?;
        self.transport
            .command(
                "Input.dispatchKeyEvent",
                json!({
                    "type": "keyUp",
                    "key": key.key.as_str(),
                    "code": key.code.as_str(),
                    "windowsVirtualKeyCode": key.virtual_code,
                    "nativeVirtualKeyCode": key.virtual_code,
                }),
            )
            .await?;
        Ok(())
    }

    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()> {
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        validate_scroll_deltas(delta_x, delta_y)?;
        self.transport
            .command(
                "Input.dispatchMouseEvent",
                json!({
                    "type": "mouseWheel",
                    "x": x,
                    "y": y,
                    "deltaX": delta_x,
                    "deltaY": delta_y,
                }),
            )
            .await?;
        Ok(())
    }

    async fn screenshot(&self, full_page: bool) -> HermesResult<String> {
        self.transport.screenshot_png_base64(full_page).await
    }

    async fn annotate_preview(&self, annotation: &str, full_page: bool) -> HermesResult<String> {
        let annotation = required_text_value(annotation, "annotation", MAX_ANNOTATION_CHARS)?;
        let encoded = serde_json::to_string(annotation)?;
        let install = format!(
            "(()=>{{const old=document.getElementById('hermes-preview-annotation');if(old)old.remove();const note=document.createElement('div');note.id='hermes-preview-annotation';note.textContent={encoded};note.style.cssText='position:fixed;left:12px;top:12px;z-index:2147483647;max-width:80vw;padding:8px 12px;background:#111;color:#fff;border:1px solid #aaa;font:14px sans-serif;white-space:pre-wrap';document.documentElement.appendChild(note);return true;}})()"
        );
        self.transport.evaluate_js(&install).await?;
        let screenshot = self.screenshot(full_page).await;
        let cleanup = self
            .transport
            .evaluate_js(
                "(()=>{const note=document.getElementById('hermes-preview-annotation');if(note)note.remove();return true;})()",
            )
            .await;
        match (screenshot, cleanup) {
            (Ok(image), Ok(_)) => Ok(image),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }
}

/// Coordinate-bounded, secret-safe desktop and browser computer-use tool.
#[derive(Clone)]
pub struct ComputerUseTool {
    backend: Arc<dyn DesktopBackend>,
    viewport: Viewport,
    redactor: VaultPreviewRedactor,
    lease_fence: Arc<dyn LeaseFence>,
    session_lease: Option<Arc<SessionLeaseFence>>,
}

impl ComputerUseTool {
    /// Construct a computer-use tool over an injected desktop backend.
    ///
    /// The tool starts with a shared [`SessionLeaseFence`] in bot control.
    /// Retain the handle from [`Self::session_lease_fence`] to signal a human
    /// takeover, or install an externally owned fence with
    /// [`Self::with_lease_fence`].
    #[must_use]
    pub fn new(backend: Arc<dyn DesktopBackend>, viewport: Viewport) -> Self {
        let session_lease = Arc::new(SessionLeaseFence::new());
        Self {
            backend,
            viewport,
            redactor: VaultPreviewRedactor::new(),
            lease_fence: Arc::clone(&session_lease) as Arc<dyn LeaseFence>,
            session_lease: Some(session_lease),
        }
    }

    /// Construct the default headless implementation over an existing CDP transport.
    ///
    /// The backend shares the tool's viewport so direct and tool-mediated
    /// coordinate dispatch are bounded identically.
    #[must_use]
    pub fn browser(transport: Arc<dyn CdpTransport>, viewport: Viewport) -> Self {
        Self::new(
            Arc::new(BrowserDesktopBackend::with_viewport(transport, viewport)),
            viewport,
        )
    }

    /// Add values which must always be removed from previews and annotations.
    #[must_use]
    pub fn with_redactor(mut self, redactor: VaultPreviewRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Install an externally owned fence for every input action.
    ///
    /// Retain the shared handle used to signal takeover. Installing a custom
    /// fence replaces the default [`SessionLeaseFence`].
    #[must_use]
    pub fn with_lease_fence(mut self, lease_fence: Arc<dyn LeaseFence>) -> Self {
        self.lease_fence = lease_fence;
        self.session_lease = None;
        self
    }

    /// Return the fence checked before every input action.
    #[must_use]
    pub fn lease_fence(&self) -> &Arc<dyn LeaseFence> {
        &self.lease_fence
    }

    /// Return the default controllable session fence, if none was replaced.
    #[must_use]
    pub fn session_lease_fence(&self) -> Option<&Arc<SessionLeaseFence>> {
        self.session_lease.as_ref()
    }

    /// Return the bounds applied to pointer and scroll coordinates.
    #[must_use]
    pub const fn viewport(&self) -> Viewport {
        self.viewport
    }

    /// Return the injected desktop backend.
    #[must_use]
    pub const fn backend(&self) -> &Arc<dyn DesktopBackend> {
        &self.backend
    }

    fn check_lease(&self) -> HermesResult<()> {
        self.lease_fence
            .check()
            .map_err(|error| HermesError::Cancelled(error.to_string()))
    }

    async fn execute_action(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let input_action = matches!(
            action,
            "mouse_move"
                | "left_click"
                | "right_click"
                | "double_click"
                | "type"
                | "key"
                | "scroll"
        );
        if input_action {
            self.check_lease()?;
        }
        let result = self.execute_action_inner(action, args, ctx).await;
        if input_action {
            // Single actions never report backend verdicts; discard the verdict
            // the input left behind so it cannot leak into a later batch.
            let _ = self.backend.take_last_verdict();
        }
        result
    }

    /// Dispatch one action without the lease check.
    ///
    /// Batch steps are fenced by [`execute_steps`] immediately before dispatch,
    /// so [`ComputerUseStepDispatcher`] calls this directly; a second check
    /// here would race a takeover and collapse the human-has-control abort
    /// into an ordinary step failure.
    async fn execute_action_inner(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        Viewport::new(self.viewport.width, self.viewport.height)?;
        match action {
            "mouse_move" => self.mouse_move(args, ctx).await,
            "left_click" => {
                self.click_action(args, ctx, MouseButton::Left, 1, "left_click")
                    .await
            }
            "right_click" => {
                self.click_action(args, ctx, MouseButton::Right, 1, "right_click")
                    .await
            }
            "double_click" => {
                self.click_action(args, ctx, MouseButton::Left, 2, "double_click")
                    .await
            }
            "type" => self.type_action(args, ctx).await,
            "key" => self.key_action(args, ctx).await,
            "scroll" => self.scroll_action(args, ctx).await,
            "screenshot" => self.screenshot_action(args, ctx).await,
            "annotate_preview" => self.annotate_action(args, ctx).await,
            "run_steps" => self.run_steps_action(args, ctx).await,
            other => Err(HermesError::Validation(format!(
                "unknown computer_use action '{other}'; expected mouse_move, left_click, right_click, double_click, type, key, scroll, screenshot, annotate_preview, or run_steps"
            ))),
        }
    }

    async fn run_steps_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        // Drain any verdict left by an earlier action so it cannot leak into step 1.
        let _ = self.backend.take_last_verdict();
        let batch = StepBatch::preflight(args, self.viewport)
            .map_err(|error| HermesError::Validation(error.to_string()))?;
        let dispatcher = ComputerUseStepDispatcher { tool: self, ctx };
        let receipt = execute_steps(&batch, &dispatcher, self.lease_fence.as_ref())
            .await
            .map_err(|error| HermesError::Cancelled(error.to_string()))?;
        let failed = !receipt.succeeded();
        let mut result = self.redacted_output(receipt.to_json(), ctx)?;
        result.is_error = failed;
        Ok(result)
    }

    async fn mouse_move(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y"])?;
        let (x, y) = self.coordinates(args)?;
        self.backend.mouse_move(x, y).await?;
        self.redacted_output(json!({"action": "mouse_move", "x": x, "y": y}), ctx)
    }

    async fn click_action(
        &self,
        args: &Value,
        ctx: &ToolContext,
        button: MouseButton,
        click_count: u8,
        action: &str,
    ) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y"])?;
        let (x, y) = self.coordinates(args)?;
        self.backend.click(x, y, button, click_count).await?;
        self.redacted_output(
            json!({
                "action": action,
                "x": x,
                "y": y,
                "button": button.as_str(),
                "click_count": click_count,
            }),
            ctx,
        )
    }

    async fn type_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "text"])?;
        let text = required_text(args, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.backend.type_text(text).await?;
        self.redacted_output(
            json!({"action": "type", "characters": text.chars().count()}),
            ctx,
        )
    }

    async fn key_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "key"])?;
        let raw = args.get("key").and_then(Value::as_str).ok_or_else(|| {
            HermesError::Validation("'key' must be a non-empty string".to_owned())
        })?;
        let key = required_key(raw)?;
        self.backend.key(key).await?;
        self.redacted_output(json!({"action": "key", "key": key}), ctx)
    }

    async fn scroll_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y", "delta_x", "delta_y"])?;
        let (x, y) = self.coordinates(args)?;
        let delta_x = optional_f64(args, "delta_x")?.unwrap_or(0.0);
        let delta_y = optional_f64(args, "delta_y")?.unwrap_or(0.0);
        validate_scroll_deltas(delta_x, delta_y)?;
        self.backend.scroll(x, y, delta_x, delta_y).await?;
        self.redacted_output(
            json!({
                "action": "scroll",
                "x": x,
                "y": y,
                "delta_x": delta_x,
                "delta_y": delta_y,
            }),
            ctx,
        )
    }

    async fn screenshot_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "full_page"])?;
        let full_page = optional_bool(args, "full_page")?.unwrap_or(false);
        let image = self.backend.screenshot(full_page).await?;
        screenshot_output("screenshot", None, image, full_page, &self.redactor, ctx)
    }

    async fn annotate_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "annotation", "full_page"])?;
        let annotation = required_text(args, "annotation", MAX_ANNOTATION_CHARS)?;
        if annotation.trim().is_empty() {
            return Err(HermesError::Validation(
                "'annotation' must not be empty".to_owned(),
            ));
        }
        let full_page = optional_bool(args, "full_page")?.unwrap_or(true);
        // Redact before the backend paints anything: whatever the preview
        // renderer draws becomes pixels in the returned PNG and can never be
        // un-redacted afterwards.
        let redacted = self.redactor.redact_with_scope(annotation, &ctx.secrets);
        let image = self.backend.annotate_preview(&redacted, full_page).await?;
        ensure_bounded_screenshot(&image)?;
        redacted_screenshot_output(
            json!({
                "action": "annotate_preview",
                "annotation": redacted,
                "mime_type": "image/png",
                "image_base64": image,
                "full_page": full_page,
            }),
            &self.redactor,
            &ctx.secrets,
        )
    }

    fn coordinates(&self, args: &Value) -> HermesResult<(f64, f64)> {
        let x = required_f64(args, "x")?;
        let y = required_f64(args, "y")?;
        ensure_in_viewport(self.viewport, x, y)?;
        Ok((x, y))
    }

    fn redacted_output(&self, value: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        redacted_output(value, &self.redactor, &ctx.secrets)
    }
}

struct ComputerUseStepDispatcher<'a> {
    tool: &'a ComputerUseTool,
    ctx: &'a ToolContext,
}

#[async_trait]
impl StepDispatcher for ComputerUseStepDispatcher<'_> {
    async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
        let result = match self
            .tool
            .execute_action_inner(step.action.as_str(), &step.arguments(), self.ctx)
            .await
        {
            Ok(result) => result,
            Err(error) => {
                // Drain any verdict the failed attempt left behind so it cannot
                // leak into the next step.
                let _ = self.tool.backend.take_last_verdict();
                return Err(step_error_kind(&error));
            }
        };
        step_verdict(&result, self.tool.backend.as_ref())
    }
}

fn step_error_kind(error: &HermesError) -> StepErrorKind {
    match error {
        HermesError::Config(_) | HermesError::Validation(_) => StepErrorKind::Validation,
        HermesError::Security(_) => StepErrorKind::Security,
        HermesError::Timeout(_) => StepErrorKind::Timeout,
        HermesError::Cancelled(_) => StepErrorKind::Cancelled,
        HermesError::Serialization(_) | HermesError::Protocol(_) => StepErrorKind::Protocol,
        HermesError::NotFound(_) | HermesError::Conflict(_) => StepErrorKind::Unavailable,
        HermesError::Io(_)
        | HermesError::Provider(_)
        | HermesError::Tool(_)
        | HermesError::Storage(_) => StepErrorKind::Backend,
    }
}

fn step_verdict(
    result: &ToolResult,
    backend: &dyn DesktopBackend,
) -> Result<StepVerdict, StepErrorKind> {
    // Always drain so a verdict left by an earlier action cannot leak into a
    // later step; a valid metadata verdict still takes precedence.
    let backend_verdict = backend.take_last_verdict();
    if result.is_error {
        return Err(StepErrorKind::Backend);
    }
    Ok(result
        .metadata
        .get("verdict")
        .and_then(Value::as_str)
        .and_then(parse_verdict)
        .unwrap_or(backend_verdict))
}

fn parse_verdict(raw: &str) -> Option<StepVerdict> {
    match raw {
        "ok" => Some(StepVerdict::Ok),
        "verified" => Some(StepVerdict::Verified),
        "suspected_noop" => Some(StepVerdict::SuspectedNoop),
        _ => None,
    }
}

impl std::fmt::Debug for ComputerUseTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ComputerUseTool")
            .field("viewport", &self.viewport)
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl Tool for ComputerUseTool {
    fn name(&self) -> &str {
        "computer_use"
    }

    fn description(&self) -> &str {
        "Perform bounded mouse, keyboard, scroll, screenshot, and annotated-preview actions through an isolated desktop backend."
    }

    fn toolset(&self) -> &str {
        "computer_use"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["mouse_move", "left_click", "right_click", "double_click", "type", "key", "scroll", "screenshot", "annotate_preview", "run_steps"]
                },
                "x": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width},
                "y": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height},
                "text": {"type": "string", "maxLength": MAX_DOM_SNAPSHOT_CHARS},
                "key": {"type": "string", "description": "One Unicode character or Enter, Escape, Tab, Backspace, Delete, Space, Home, End, PageUp, PageDown, or an arrow key."},
                "delta_x": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA},
                "delta_y": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA},
                "full_page": {"type": "boolean"},
                "annotation": {"type": "string", "maxLength": MAX_ANNOTATION_CHARS},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["mouse_move", "left_click", "right_click", "double_click", "type", "key", "scroll"]
                            },
                            "x": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width},
                            "y": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height},
                            "text": {"type": "string", "minLength": 1, "maxLength": MAX_DOM_SNAPSHOT_CHARS},
                            "key": {"type": "string", "minLength": 1},
                            "delta_x": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA},
                            "delta_y": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA}
                        },
                        "required": ["action"],
                        "additionalProperties": false
                    },
                    "minItems": 1,
                    "maxItems": MAX_BATCH_STEPS
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    fn prepare_approval(
        &self,
        args: &Value,
        _ctx: &ToolContext,
    ) -> HermesResult<Option<hermes_tools::PreparedApproval>> {
        let action = normalized_action(args)?;
        if action == "run_steps" {
            StepBatch::preflight(args, self.viewport)
                .map_err(|error| HermesError::Validation(error.to_string()))?;
        }
        Ok(None)
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match self.execute_validated(&args, ctx).await {
            Ok(result) => Ok(result),
            Err(error) => Err(redact_browser_error(&self.redactor, &ctx.secrets, error)),
        }
    }
}

impl ComputerUseTool {
    /// Normalize and dispatch one action; [`ComputerUseTool::execute`] redacts
    /// every propagated error.
    async fn execute_validated(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = normalized_action(args)?;
        self.execute_action(action.as_str(), args, ctx).await
    }
}

struct KeyStroke {
    key: String,
    code: String,
    virtual_code: u32,
    text: Option<String>,
}

impl KeyStroke {
    fn parse(raw: &str) -> HermesResult<Self> {
        let (key, code, virtual_code, text) = match raw {
            "Enter" => ("Enter", "Enter", 13, Some("\r")),
            "Escape" => ("Escape", "Escape", 27, None),
            "Tab" => ("Tab", "Tab", 9, None),
            "Backspace" => ("Backspace", "Backspace", 8, None),
            "Delete" => ("Delete", "Delete", 46, None),
            "Space" => (" ", "Space", 32, Some(" ")),
            "Home" => ("Home", "Home", 36, None),
            "End" => ("End", "End", 35, None),
            "PageUp" => ("PageUp", "PageUp", 33, None),
            "PageDown" => ("PageDown", "PageDown", 34, None),
            "ArrowUp" => ("ArrowUp", "ArrowUp", 38, None),
            "ArrowDown" => ("ArrowDown", "ArrowDown", 40, None),
            "ArrowLeft" => ("ArrowLeft", "ArrowLeft", 37, None),
            "ArrowRight" => ("ArrowRight", "ArrowRight", 39, None),
            _ => return Self::character(raw),
        };
        Ok(Self {
            key: key.to_owned(),
            code: code.to_owned(),
            virtual_code,
            text: text.map(str::to_owned),
        })
    }

    fn character(raw: &str) -> HermesResult<Self> {
        let mut chars = raw.chars();
        let Some(character) = chars.next() else {
            return Err(HermesError::Validation(
                "'key' must not be empty".to_owned(),
            ));
        };
        if chars.next().is_some() || character.is_control() {
            return Err(HermesError::Validation(
                "'key' must be one non-control Unicode character or a supported named key"
                    .to_owned(),
            ));
        }
        let key = character.to_string();
        let code = if character.is_ascii_alphabetic() {
            format!("Key{}", character.to_ascii_uppercase())
        } else if character.is_ascii_digit() {
            format!("Digit{character}")
        } else {
            String::new()
        };
        let virtual_code = if character.is_ascii() {
            u32::from(character.to_ascii_uppercase() as u8)
        } else {
            0
        };
        Ok(Self {
            key: key.clone(),
            code,
            virtual_code,
            text: Some(key),
        })
    }
}

#[allow(clippy::needless_pass_by_value)]
fn screenshot_output(
    action: &str,
    tab: Option<(&str, &str)>,
    image_base64: String,
    full_page: bool,
    redactor: &VaultPreviewRedactor,
    ctx: &ToolContext,
) -> HermesResult<ToolResult> {
    ensure_bounded_screenshot(&image_base64)?;
    let (session_id, tab_name) = tab.unzip();
    redacted_screenshot_output(
        json!({
            "action": action,
            "session_id": session_id,
            "tab": tab_name,
            "mime_type": "image/png",
            "image_base64": image_base64,
            "full_page": full_page,
        }),
        redactor,
        &ctx.secrets,
    )
}

struct BoundedJsonWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedJsonWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedJsonWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "serialized JSON exceeded maximum size",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn serialize_bounded_json(value: &Value, limit: usize) -> HermesResult<String> {
    let mut writer = BoundedJsonWriter::new(limit);
    if let Err(error) = serde_json::to_writer(&mut writer, value) {
        if writer.exceeded {
            return Err(HermesError::Protocol(format!(
                "browser tool output exceeds {limit}-byte limit"
            )));
        }
        return Err(error.into());
    }
    String::from_utf8(writer.buf).map_err(|error| {
        HermesError::Protocol(format!("browser tool output is not valid UTF-8: {error}"))
    })
}

#[allow(clippy::needless_pass_by_value)]
fn redacted_output(
    value: Value,
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
) -> HermesResult<ToolResult> {
    let value = redactor.redact_json_with_scope(&value, secrets);
    finish_tool_output(value)
}

#[allow(clippy::needless_pass_by_value)]
fn redacted_screenshot_output(
    value: Value,
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
) -> HermesResult<ToolResult> {
    let value = redactor.redact_json_with_scope_exempt_image(&value, secrets);
    finish_tool_output(value)
}

fn finish_tool_output(value: Value) -> HermesResult<ToolResult> {
    let output = serialize_bounded_json(&value, DEFAULT_MAX_PAYLOAD_BYTES)?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: value,
    })
}

/// Redact secrets and URL credentials from an error leaving a browser or
/// computer-use tool boundary, preserving the original [`HermesError`] variant.
///
/// Applied at the single `execute` chokepoint of [`BrowserTool`] and
/// [`ComputerUseTool`] so transport, session, and backend failures can never
/// echo raw credentials, active scope secrets, or URL userinfo and query
/// strings to the model regardless of which inner layer produced them.
fn redact_browser_error(
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
    error: HermesError,
) -> HermesError {
    let redact =
        |message: &str| scrub_url_credentials(&redactor.redact_with_scope(message, secrets));
    match error {
        HermesError::Config(message) => HermesError::Config(redact(&message)),
        HermesError::Io(error) => HermesError::Io(std::io::Error::new(
            error.kind(),
            redact(&error.to_string()),
        )),
        HermesError::Serialization(message) => HermesError::Serialization(redact(&message)),
        HermesError::NotFound(message) => HermesError::NotFound(redact(&message)),
        HermesError::Security(message) => HermesError::Security(redact(&message)),
        HermesError::Provider(message) => HermesError::Provider(redact(&message)),
        HermesError::Tool(message) => HermesError::Tool(redact(&message)),
        HermesError::Storage(message) => HermesError::Storage(redact(&message)),
        HermesError::Conflict(message) => HermesError::Conflict(redact(&message)),
        HermesError::Protocol(message) => HermesError::Protocol(redact(&message)),
        HermesError::Validation(message) => HermesError::Validation(redact(&message)),
        HermesError::Cancelled(message) => HermesError::Cancelled(redact(&message)),
        HermesError::Timeout(message) => HermesError::Timeout(redact(&message)),
    }
}

/// Strip userinfo, query strings, and fragments from URL-shaped substrings.
///
/// Applied after scope and credential-shape redaction so an error echoing a
/// navigated URL cannot disclose embedded credentials or query parameters
/// even when they match no registered secret. The scheme, host, and explicit
/// port are retained for diagnostics.
fn scrub_url_credentials(message: &str) -> String {
    let mut sanitized = message.to_owned();
    for candidate in url_candidates(message) {
        if let Ok(url) = Url::parse(&candidate) {
            let scrubbed = match (url.host_str(), url.port()) {
                (Some(host), Some(port)) => format!("{}://{host}:{port}", url.scheme()),
                (Some(host), None) => format!("{}://{host}", url.scheme()),
                _ => format!("{}://[REDACTED_URL]", url.scheme()),
            };
            sanitized = sanitized.replace(&candidate, &scrubbed);
        }
    }
    sanitized
}

/// Return the maximal non-whitespace substrings of `message` that begin with
/// one of the supported URL scheme prefixes.
fn url_candidates(message: &str) -> Vec<String> {
    const SUPPORTED_SCHEMES: [&str; 4] = ["http://", "https://", "ws://", "wss://"];
    let mut candidates = Vec::new();
    for token in message.split_whitespace() {
        let start = SUPPORTED_SCHEMES
            .into_iter()
            .filter_map(|scheme| token.find(scheme))
            .min();
        if let Some(start) = start {
            candidates.push(token[start..].to_owned());
        }
    }
    candidates
}

/// Render the operator-configured CDP endpoint for model-visible output.
///
/// Only the scheme survives: the endpoint authority (host, port, userinfo,
/// query, and path) is internal infrastructure and must not reach the model.
fn redacted_endpoint(endpoint: &str) -> String {
    match Url::parse(endpoint.trim()) {
        Ok(url) => format!("{}://[REDACTED_URL]", url.scheme()),
        Err(_) => "[REDACTED_URL]".to_owned(),
    }
}

/// Refuse a screenshot payload above [`MAX_SCREENSHOT_BASE64_BYTES`] before it
/// is cloned into the output JSON or scanned by the redactor.
fn ensure_bounded_screenshot(image_base64: &str) -> HermesResult<()> {
    if image_base64.len() > MAX_SCREENSHOT_BASE64_BYTES {
        return Err(HermesError::Protocol(format!(
            "screenshot base64 payload of {} bytes exceeds the {MAX_SCREENSHOT_BASE64_BYTES}-byte limit",
            image_base64.len()
        )));
    }
    Ok(())
}

fn ensure_object(args: &Value) -> HermesResult<()> {
    if args.is_object() {
        return Ok(());
    }
    Err(HermesError::Validation(
        "tool arguments must be a JSON object".to_owned(),
    ))
}

fn normalized_action(args: &Value) -> HermesResult<String> {
    ensure_object(args)?;
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|action| !action.is_empty())
        .ok_or_else(|| HermesError::Validation("'action' must be a non-empty string".to_owned()))?
        .to_ascii_lowercase();
    if matches!(
        action.as_str(),
        "mouse_move"
            | "left_click"
            | "right_click"
            | "double_click"
            | "type"
            | "key"
            | "scroll"
            | "screenshot"
            | "annotate_preview"
            | "run_steps"
    ) {
        return Ok(action);
    }
    Err(HermesError::Validation(format!(
        "unknown computer_use action '{action}'; expected mouse_move, left_click, right_click, double_click, type, key, scroll, screenshot, annotate_preview, or run_steps"
    )))
}

fn ensure_fields(args: &Value, allowed: &[&str]) -> HermesResult<()> {
    let object = args.as_object().ok_or_else(|| {
        HermesError::Validation("tool arguments must be a JSON object".to_owned())
    })?;
    if let Some(field) = object
        .keys()
        .find(|field| !allowed.contains(&field.as_str()))
    {
        return Err(HermesError::Validation(format!(
            "unknown argument '{field}' for this action"
        )));
    }
    Ok(())
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

/// Trim and parse a `key` argument exactly as it is dispatched to the backend.
///
/// Shared with batch preflight in [`crate::run_steps`] so single actions and
/// batch steps accept and reject exactly the same keys.
pub(crate) fn required_key(raw: &str) -> HermesResult<&str> {
    let key = raw.trim();
    if key.is_empty() {
        return Err(HermesError::Validation(
            "'key' must be a non-empty string".to_owned(),
        ));
    }
    KeyStroke::parse(key)?;
    Ok(key)
}

fn required_text<'a>(args: &'a Value, key: &str, maximum: usize) -> HermesResult<&'a str> {
    let value = args
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a string")))?;
    required_text_value(value, key, maximum)
}

pub(crate) fn required_text_value<'a>(
    value: &'a str,
    key: &str,
    maximum: usize,
) -> HermesResult<&'a str> {
    if value.is_empty() {
        return Err(HermesError::Validation(format!(
            "'{key}' must not be empty"
        )));
    }
    if value.len() > maximum {
        return Err(HermesError::Validation(format!(
            "'{key}' exceeds {maximum} bytes"
        )));
    }
    Ok(value)
}

fn tab_name(args: &Value) -> HermesResult<String> {
    match args.get("tab") {
        None | Some(Value::Null) => Ok(DEFAULT_TAB.to_owned()),
        Some(Value::String(tab)) if !tab.trim().is_empty() => Ok(tab.trim().to_owned()),
        Some(_) => Err(HermesError::Validation(
            "'tab' must be a non-empty string".to_owned(),
        )),
    }
}

fn optional_bool(args: &Value, key: &str) -> HermesResult<Option<bool>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be a boolean"
        ))),
    }
}

fn optional_usize(args: &Value, key: &str) -> HermesResult<Option<usize>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(value)) => {
            let value = value.as_u64().ok_or_else(|| {
                HermesError::Validation(format!("'{key}' must be a non-negative integer"))
            })?;
            let value = usize::try_from(value).map_err(|_| {
                HermesError::Validation(format!("'{key}' exceeds this platform's size limit"))
            })?;
            Ok(Some(value))
        }
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be a non-negative integer"
        ))),
    }
}

fn required_f64(args: &Value, key: &str) -> HermesResult<f64> {
    let value = args
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a finite number")))?;
    ensure_finite(value, key)?;
    Ok(value)
}

fn optional_f64(args: &Value, key: &str) -> HermesResult<Option<f64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => required_f64(args, key).map(Some),
    }
}

fn ensure_finite(value: f64, key: &str) -> HermesResult<()> {
    if value.is_finite() {
        return Ok(());
    }
    Err(HermesError::Validation(format!("'{key}' must be finite")))
}

fn ensure_finite_coordinate(value: f64, key: &str) -> HermesResult<()> {
    ensure_finite(value, key)?;
    if value < 0.0 {
        return Err(HermesError::Validation(format!(
            "'{key}' must be non-negative"
        )));
    }
    Ok(())
}

fn ensure_in_viewport(viewport: Viewport, x: f64, y: f64) -> HermesResult<()> {
    ensure_finite_coordinate(x, "x")?;
    ensure_finite_coordinate(y, "y")?;
    if viewport.contains(x, y) {
        return Ok(());
    }
    Err(HermesError::Validation(format!(
        "coordinates ({x}, {y}) are outside viewport {}x{}",
        viewport.width, viewport.height
    )))
}

fn validate_scroll_deltas(delta_x: f64, delta_y: f64) -> HermesResult<()> {
    ensure_finite(delta_x, "delta_x")?;
    ensure_finite(delta_y, "delta_y")?;
    if delta_x.abs() > MAX_SCROLL_DELTA || delta_y.abs() > MAX_SCROLL_DELTA {
        return Err(HermesError::Validation(format!(
            "scroll deltas must be between -{MAX_SCROLL_DELTA} and {MAX_SCROLL_DELTA}"
        )));
    }
    if delta_x == 0.0 && delta_y == 0.0 {
        return Err(HermesError::Validation(
            "at least one scroll delta must be non-zero".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use hermes_core::{ApprovalConfig, ApprovalMode, HermesHome, SessionId};
    use hermes_security::{ApprovalEngine, PathPolicy};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
    use tempfile::TempDir;

    #[test]
    fn browser_contract_exposes_every_action() {
        let tool = BrowserTool::new(
            Arc::new(BrowserSessionManager::default()),
            BrowserUrlPolicy::new(),
        );
        assert_eq!(tool.name(), "browser");
        assert_eq!(tool.toolset(), "browser");
        let schema = tool.parameters_schema();
        let actions = schema["properties"]["action"]["enum"].as_array().unwrap();
        assert_eq!(actions.len(), 10);
        assert!(actions.contains(&json!("open")));
        assert!(schema["properties"].get("endpoint").is_none());
        assert_eq!(schema["additionalProperties"], false);
    }

    #[test]
    fn browser_tool_with_cdp_config_keeps_new_backward_compatible() {
        let sessions = Arc::new(BrowserSessionManager::default());
        let lazy = BrowserTool::with_cdp_config(
            Arc::clone(&sessions),
            BrowserUrlPolicy::new(),
            CdpConfig::new("http://127.0.0.1:9222"),
        );
        assert!(
            lazy.cdp_config
                .as_ref()
                .is_some_and(|config| config.endpoint == "http://127.0.0.1:9222")
        );
        let plain = BrowserTool::new(sessions, BrowserUrlPolicy::new());
        assert!(plain.cdp_config.is_none());
        assert_eq!(lazy.name(), plain.name());
    }

    #[test]
    fn bounded_helpers_reject_invalid_coordinates_keys_and_fields() {
        let viewport = Viewport::new(100, 50).unwrap();
        assert!(ensure_in_viewport(viewport, 99.0, 49.0).is_ok());
        assert!(ensure_in_viewport(viewport, 100.0, 0.0).is_err());
        assert!(validate_scroll_deltas(0.0, 0.0).is_err());
        assert!(validate_scroll_deltas(0.0, 120.0).is_ok());
        assert!(KeyStroke::parse("Enter").is_ok());
        assert!(KeyStroke::parse("Ctrl+L").is_err());
        assert!(ensure_fields(&json!({"action": "tabs", "typo": true}), &["action"]).is_err());
    }

    #[test]
    fn redacted_output_is_compact_bounded_and_resists_nesting_amplification() {
        let mut nested = Value::Null;
        for _ in 0..126 {
            nested = Value::Array(vec![nested]);
        }
        let result = redacted_output(
            nested,
            &VaultPreviewRedactor::new(),
            &SecretScope::in_memory(),
        )
        .unwrap();
        assert!(!result.output.contains('\n'));
        // Compact 126-level nested array around `null` is 256 bytes (not ~30+ KiB pretty-printed).
        assert_eq!(result.output.len(), 126 * 2 + 4);

        let oversized = json!({"payload": "x".repeat(DEFAULT_MAX_PAYLOAD_BYTES + 1)});
        let error = redacted_output(
            oversized,
            &VaultPreviewRedactor::new(),
            &SecretScope::in_memory(),
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
    }

    fn test_context(root: &Path, secrets: SecretScope) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: Some("browser-tools-test".to_owned()),
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId::generate(),
            secrets: Arc::new(secrets),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    /// CDP transport whose every command fails with a fixed diagnostic.
    struct FailingTransport {
        message: String,
    }

    #[async_trait]
    impl CdpTransport for FailingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Err(HermesError::Protocol(self.message.clone()))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport serving one fixed DOM string for `Runtime.evaluate`.
    struct StaticDomTransport {
        dom: String,
    }

    #[async_trait]
    impl CdpTransport for StaticDomTransport {
        async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
            match method {
                "Runtime.evaluate" => Ok(json!({
                    "result": {"type": "string", "value": self.dom.clone()}
                })),
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport returning one fixed base64 screenshot payload.
    struct ScreenshotTransport {
        data: String,
    }

    #[async_trait]
    impl CdpTransport for ScreenshotTransport {
        async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
            match method {
                "Page.captureScreenshot" => Ok(json!({"data": self.data.clone()})),
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport counting dispatched commands.
    #[derive(Default)]
    struct CountingTransport {
        commands: AtomicUsize,
    }

    #[async_trait]
    impl CdpTransport for CountingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            self.commands.fetch_add(1, Ordering::SeqCst);
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// Desktop backend failing every primitive with a fixed diagnostic.
    struct FailingBackend {
        message: String,
    }

    #[async_trait]
    impl DesktopBackend for FailingBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Err(HermesError::Provider(self.message.clone()))
        }
    }

    /// Desktop backend returning a fixed screenshot payload.
    struct FixedScreenshotBackend {
        data: String,
    }

    #[async_trait]
    impl DesktopBackend for FixedScreenshotBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(self.data.clone())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(self.data.clone())
        }
    }

    #[tokio::test]
    async fn browser_tool_errors_redact_scope_secrets_and_url_credentials() {
        let directory = TempDir::new().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("TOOL_SECRET", "browser-secret-9911").unwrap();
        let ctx = test_context(directory.path(), secrets);
        let transport = Arc::new(FailingTransport {
            message: "CDP transport failed for https://user:leaky-pw@example.test/docs?state=opaquestring1 with scope value browser-secret-9911 embedded".to_owned(),
        });
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(ctx.session_id.as_str(), "main", transport)
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

        let error = tool
            .execute(json!({"action": "evaluate", "expression": "1"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains("browser-secret-9911"), "{rendered}");
        assert!(!rendered.contains("leaky-pw"), "{rendered}");
        assert!(!rendered.contains("opaquestring1"), "{rendered}");
        assert!(!rendered.contains("user:"), "{rendered}");
        assert!(rendered.contains("https://example.test"), "{rendered}");
    }

    #[tokio::test]
    async fn computer_use_tool_errors_redact_scope_secrets_and_url_credentials() {
        let directory = TempDir::new().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("DESKTOP_SECRET", "desktop-secret-4422")
            .unwrap();
        let ctx = test_context(directory.path(), secrets);
        let tool = ComputerUseTool::new(
            Arc::new(FailingBackend {
                message: "desktop driver failed at https://user:desktop-pw@driver.example.test/v1?session=opaquevalue99 while desktop-secret-4422 was live".to_owned(),
            }),
            Viewport::new(640, 480).unwrap(),
        );

        let error = tool
            .execute(json!({"action": "mouse_move", "x": 10.0, "y": 20.0}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains("desktop-secret-4422"), "{rendered}");
        assert!(!rendered.contains("desktop-pw"), "{rendered}");
        assert!(!rendered.contains("opaquevalue99"), "{rendered}");
        assert!(!rendered.contains("user:"), "{rendered}");
        assert!(
            rendered.contains("https://driver.example.test"),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn browser_snapshot_bounds_raw_reads_and_keeps_straddling_redaction() {
        let directory = TempDir::new().unwrap();

        // A raw DOM above the pre-redaction cap fails closed before any
        // redaction scan or truncation clone can run.
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(StaticDomTransport {
                    dom: "x".repeat(raw_dom_snapshot_bytes(1) + 1),
                }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());
        let error = tool
            .execute(json!({"action": "snapshot", "max_chars": 1}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(error.to_string().contains("pre-redaction cap"), "{error}");

        // A secret straddling `max_chars` still redacts in full before the
        // output is truncated.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("STRADDLE_SECRET", "straddle-secret-777")
            .unwrap();
        let ctx = test_context(directory.path(), secrets);
        let dom = format!("{}straddle-secret-777{}", "a".repeat(40), "b".repeat(40));
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(StaticDomTransport { dom }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

        let snapshot = tool
            .execute(json!({"action": "snapshot", "max_chars": 45}), &ctx)
            .await
            .unwrap();
        let html = snapshot.metadata["html"].as_str().unwrap();
        assert!(html.chars().count() <= 45, "{html}");
        assert!(!html.contains("straddle"), "{html}");
        assert!(!html.contains("secret-777"), "{html}");
        assert_eq!(snapshot.metadata["truncated"], true);

        let full = tool
            .execute(json!({"action": "snapshot", "max_chars": 120}), &ctx)
            .await
            .unwrap();
        assert_eq!(full.metadata["truncated"], false);
        assert_eq!(
            full.metadata["html"].as_str().unwrap(),
            format!("{}[REDACTED]{}", "a".repeat(40), "b".repeat(40))
        );
    }

    #[tokio::test]
    async fn oversized_screenshots_fail_closed_before_json_redaction() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let oversized = "A".repeat(MAX_SCREENSHOT_BASE64_BYTES + 4);

        // Browser screenshots are refused before the payload is cloned into
        // the output JSON or scanned by the redactor.
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(ScreenshotTransport {
                    data: oversized.clone(),
                }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());
        let error = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(
            error.to_string().contains("screenshot base64 payload"),
            "{error}"
        );

        // Computer-use screenshots and annotated previews fail the same way.
        let tool = ComputerUseTool::new(
            Arc::new(FixedScreenshotBackend {
                data: oversized.clone(),
            }),
            Viewport::default(),
        );
        for args in [
            json!({"action": "screenshot"}),
            json!({"action": "annotate_preview", "annotation": "preview"}),
        ] {
            let error = tool.execute(args, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Protocol(_)), "{error}");
            assert!(
                error.to_string().contains("screenshot base64 payload"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn browser_desktop_backend_enforces_viewport_upper_bounds() {
        let transport = Arc::new(CountingTransport::default());
        let backend = BrowserDesktopBackend::with_viewport(
            Arc::clone(&transport) as Arc<dyn CdpTransport>,
            Viewport::new(100, 50).unwrap(),
        );

        assert!(backend.mouse_move(99.0, 49.0).await.is_ok());
        for (x, y) in [(100.0, 0.0), (0.0, 50.0), (f64::INFINITY, 1.0), (-1.0, 0.0)] {
            assert!(backend.mouse_move(x, y).await.is_err(), "({x}, {y})");
        }
        assert!(
            backend
                .click(101.0, 10.0, MouseButton::Left, 1)
                .await
                .is_err()
        );
        assert!(backend.scroll(10.0, 60.0, 0.0, -120.0).await.is_err());
        assert_eq!(transport.commands.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn open_output_redacts_internal_endpoint_authority() {
        assert_eq!(
            redacted_endpoint("http://127.0.0.1:9222"),
            "http://[REDACTED_URL]"
        );
        assert_eq!(
            redacted_endpoint("https://browser.example.test:9222/json/version"),
            "https://[REDACTED_URL]"
        );
        for endpoint in [
            "http://user:pass@127.0.0.1:9222?token=abcdefgh",
            "ws://browser.example.test/devtools/browser/1",
            "not a url",
        ] {
            let rendered = redacted_endpoint(endpoint);
            assert!(!rendered.contains("user"), "{endpoint}: {rendered}");
            assert!(!rendered.contains("pass"), "{endpoint}: {rendered}");
            assert!(!rendered.contains("token"), "{endpoint}: {rendered}");
            assert!(
                !rendered.contains("browser.example.test"),
                "{endpoint}: {rendered}"
            );
            assert!(!rendered.contains("127.0.0.1"), "{endpoint}: {rendered}");
        }
    }
}
