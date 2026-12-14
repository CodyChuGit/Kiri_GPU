//! hermes-gate: an OpenAI-compatible role router for Hermes on the 3090 box.
//!
//! Hermes talks to one base URL (http://127.0.0.1:8400/v1) and picks a *role* as its model:
//!   box/fast      -> Inkling 2 Mini on maya-ik2 (one card, the always-on brain)
//!   box/research  -> DeepSeek V4.1 on Maya-S (both cards; hard plans, long research)
//!   box/character -> GLM-Steam S24 on Maya (one card)
//! The role map lives in a TOML file (gate.toml). For each request the gate makes sure the
//! role's engine is up: if it is down it asks kiri-sched for it (`use RT MIN --by hermes`,
//! never --force), waits until it answers, then streams the reply through untouched
//! (tool calls included). If the cards are taken by someone else's work it answers 503 with
//! who holds them instead of evicting anything. A two-card role (DeepSeek) gives the cards
//! back to its `return_to` role (Inkling) after `linger_secs` with no requests.

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures::StreamExt;
use hermes_box::{log, sched::Sched};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default = "d_listen")]
    listen: String,
    #[serde(default = "d_socket")]
    admin_socket: String,
    #[serde(default = "d_by")]
    by: String,
    #[serde(default)]
    default_role: Option<String>,
    /// Answer "GPUs busy" as a normal assistant reply (200) instead of a 503 that clients retry.
    #[serde(default = "yes")]
    busy_reply: bool,
    #[serde(rename = "role")]
    roles: Vec<Role>,
}
fn d_listen() -> String {
    "127.0.0.1:8400".into()
}
fn d_socket() -> String {
    "/run/kiri-sched/admin.sock".into()
}
fn yes() -> bool {
    true
}
fn d_by() -> String {
    "hermes".into()
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
struct Role {
    /// What Hermes sends as "model" (e.g. "box/fast").
    name: String,
    #[serde(default)]
    description: String,
    /// Other names that map to this role (e.g. the engine's own model id).
    #[serde(default)]
    aliases: Vec<String>,
    /// kiri-sched runtime that serves it.
    runtime: String,
    /// Cards the runtime needs (1 or 2).
    #[serde(default = "one")]
    cards: usize,
    /// OpenAI base URL of the engine (…/v1).
    upstream: String,
    /// The engine's model id.
    model: String,
    /// URL that answers 200 once the engine serves (default: upstream + /models).
    #[serde(default)]
    health: Option<String>,
    /// Minutes the hold lasts after ready (renewed while in use).
    #[serde(default = "d_hold")]
    hold_minutes: u64,
    #[serde(default = "d_ready")]
    ready_timeout_secs: u64,
    /// Runtimes this role may replace when they are idle and nobody holds them.
    #[serde(default)]
    idle_ok: Vec<String>,
    /// If this role's engine is down but the fallback role's engine is up, serve there.
    #[serde(default)]
    fallback: Option<String>,
    /// After this many seconds with no request, hand the cards back to `return_to`.
    #[serde(default)]
    linger_secs: Option<u64>,
    #[serde(default)]
    return_to: Option<String>,
    /// Run after the runtime is ready (e.g. start an engine container as the runtime's child).
    /// Gets CARD (card index), RT, PORT in the environment.
    #[serde(default)]
    start_cmd: Vec<String>,
    /// JSON fields merged into each request when the client did not set them.
    #[serde(default)]
    defaults: serde_json::Map<String, Value>,
    /// Context window advertised in /v1/models.
    #[serde(default)]
    context_length: Option<u64>,
}
fn one() -> usize {
    1
}
fn d_hold() -> u64 {
    30
}
fn d_ready() -> u64 {
    900
}

impl Role {
    fn health_url(&self) -> String {
        self.health
            .clone()
            .unwrap_or_else(|| format!("{}/models", self.upstream.trim_end_matches('/')))
    }
}

#[derive(Default)]
struct Usage {
    inflight: Arc<AtomicUsize>,
    last_used: Option<Instant>,
    last_hold: Option<Instant>,
}

struct App {
    cfg: Config,
    sched: Sched,
    http: reqwest::Client,
    probe: reqwest::Client,
    switch: Mutex<()>,
    usage: Mutex<HashMap<String, Usage>>,
}

type Shared = Arc<App>;

enum GateError {
    Busy(String),
    Bad(StatusCode, String),
}

impl IntoResponse for GateError {
    fn into_response(self) -> Response {
        let (code, kind, msg, retry) = match self {
            GateError::Busy(m) => {
                log("busy", json!({"message": m}));
                (StatusCode::SERVICE_UNAVAILABLE, "gpu_busy", m, true)
            }
            GateError::Bad(c, m) => (c, "invalid_request_error", m, false),
        };
        let mut r = (
            code,
            Json(json!({"error": {"message": msg, "type": kind, "code": kind}})),
        )
            .into_response();
        if retry {
            r.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("120"));
        }
        r
    }
}

impl App {
    fn role(&self, model: &str) -> Option<&Role> {
        self.cfg
            .roles
            .iter()
            .find(|r| r.name == model || r.aliases.iter().any(|a| a == model))
    }
    fn role_named(&self, name: &str) -> Option<&Role> {
        self.cfg.roles.iter().find(|r| r.name == name)
    }

    async fn healthy(&self, role: &Role) -> bool {
        matches!(self.probe.get(role.health_url()).send().await, Ok(r) if r.status().is_success())
    }

    /// Makes sure `role` (or its fallback) can answer now. Returns the role to send to.
    async fn ensure(&self, role: &Role) -> Result<Role, GateError> {
        if self.healthy(role).await {
            self.refresh_hold(role).await;
            return Ok(role.clone());
        }
        if let Some(fb) = role.fallback.as_deref().and_then(|f| self.role_named(f)) {
            // Only while hermes itself holds the fallback (e.g. DeepSeek it started for research);
            // an engine someone else left loaded is not ours to borrow.
            let ours = self
                .usage
                .lock()
                .await
                .get(&fb.name)
                .and_then(|u| u.last_hold)
                .is_some_and(|t| t.elapsed() < Duration::from_secs(fb.hold_minutes * 60 + 600));
            if ours && self.healthy(fb).await {
                log("fallback", json!({"role": role.name, "to": fb.name}));
                return Ok(fb.clone());
            }
        }
        let _switching = self.switch.lock().await;
        if self.healthy(role).await {
            return Ok(role.clone());
        }
        self.start(role).await?;
        Ok(role.clone())
    }

    async fn start(&self, role: &Role) -> Result<(), GateError> {
        let busy = |m: String| GateError::Busy(m);
        let status = self
            .sched
            .status()
            .await
            .map_err(|e| busy(format!("kiri-sched is not answering: {e:#}")))?;
        let state = Sched::rt_state(&status, &role.runtime);
        if state != "ready" && state != "starting" {
            let ours: Vec<&str> = self.cfg.roles.iter().map(|r| r.runtime.as_str()).collect();
            let idle_ok: Vec<&str> = role.idle_ok.iter().map(String::as_str).collect();
            let by_tools = format!("{}-tools", self.cfg.by);
            let room = Sched::room(&status, &ours, &[&self.cfg.by, &by_tools], &idle_ok);
            if room.usable_cards < role.cards {
                return Err(busy(format!(
                    "{} ({}) needs {} free GPU card(s) and the box has {} for hermes right now: {}. \
                     Nothing was evicted; try again later{}.",
                    role.name,
                    role.model,
                    role.cards,
                    room.usable_cards,
                    room.blockers.join("; "),
                    if role.cards > 1 {
                        " or carry on with box/fast"
                    } else {
                        ""
                    }
                )));
            }
        }
        log(
            "use",
            json!({"role": role.name, "runtime": role.runtime, "state_before": state}),
        );
        self.sched
            .use_rt(&role.runtime, role.hold_minutes, &self.cfg.by)
            .await
            .map_err(|e| busy(format!("{e:#}. Nothing was evicted; try again later.")))?;
        self.mark_hold(role).await;
        let deadline = Instant::now() + Duration::from_secs(role.ready_timeout_secs);
        // Wait for the runtime itself, then (if any) run the start hook, then wait for the engine.
        let mut hook_done = role.start_cmd.is_empty();
        loop {
            if hook_done && self.healthy(role).await {
                log("ready", json!({"role": role.name, "runtime": role.runtime}));
                return Ok(());
            }
            if Instant::now() > deadline {
                return Err(busy(format!(
                    "{} did not come up within {} s",
                    role.runtime, role.ready_timeout_secs
                )));
            }
            if let Ok(st) = self.sched.status().await {
                let s = Sched::rt_state(&st, &role.runtime);
                if s == "fenced" {
                    return Err(busy(format!(
                        "{} is fenced after repeated failures (kiri-sched unfence {})",
                        role.runtime, role.runtime
                    )));
                }
                if !hook_done && s == "ready" {
                    let card = Sched::rt_cards(&st, &role.runtime)
                        .first()
                        .map(u64::to_string)
                        .unwrap_or_default();
                    self.run_hook(role, &card).await?;
                    hook_done = true;
                }
            }
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
    }

    async fn run_hook(&self, role: &Role, card: &str) -> Result<(), GateError> {
        let port = reqwest::Url::parse(&role.upstream)
            .ok()
            .and_then(|u| u.port())
            .unwrap_or(0);
        log(
            "start_cmd",
            json!({"role": role.name, "cmd": role.start_cmd, "card": card}),
        );
        let out = tokio::process::Command::new(&role.start_cmd[0])
            .args(&role.start_cmd[1..])
            .env("CARD", card)
            .env("RT", &role.runtime)
            .env("PORT", port.to_string())
            .output()
            .await
            .map_err(|e| GateError::Busy(format!("start_cmd failed to run: {e}")))?;
        if !out.status.success() {
            return Err(GateError::Busy(format!(
                "start_cmd for {} failed: {}",
                role.name,
                String::from_utf8_lossy(&out.stderr)
                    .chars()
                    .rev()
                    .take(600)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>()
            )));
        }
        Ok(())
    }

    async fn mark_hold(&self, role: &Role) {
        let mut u = self.usage.lock().await;
        u.entry(role.name.clone()).or_default().last_hold = Some(Instant::now());
    }

    /// Renews the hold on a role we use, at most every hold_minutes/2. Only renews a hold
    /// hermes already had (never takes a runtime someone else started).
    async fn refresh_hold(&self, role: &Role) {
        let stale = {
            let u = self.usage.lock().await;
            match u.get(&role.name).and_then(|x| x.last_hold) {
                Some(t) => t.elapsed() > Duration::from_secs(role.hold_minutes * 30),
                None => false,
            }
        };
        if stale {
            match self
                .sched
                .use_rt(&role.runtime, role.hold_minutes, &self.cfg.by)
                .await
            {
                Ok(_) => self.mark_hold(role).await,
                Err(e) => log(
                    "renew_failed",
                    json!({"role": role.name, "error": format!("{e:#}")}),
                ),
            }
        }
    }

    async fn begin(&self, role: &Role) -> InflightGuard {
        let mut u = self.usage.lock().await;
        let e = u.entry(role.name.clone()).or_default();
        e.inflight.fetch_add(1, Ordering::SeqCst);
        e.last_used = Some(Instant::now());
        InflightGuard(e.inflight.clone())
    }

    /// After a lingering role (DeepSeek) has been idle long enough, give the cards back.
    fn schedule_return(self: &Arc<Self>, role: Role) {
        let (Some(linger), Some(back)) = (role.linger_secs, role.return_to.clone()) else {
            return;
        };
        let app = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(linger)).await;
            {
                let u = app.usage.lock().await;
                if let Some(x) = u.get(&role.name) {
                    let idle = x.inflight.load(Ordering::SeqCst) == 0
                        && x.last_used
                            .is_none_or(|t| t.elapsed() >= Duration::from_secs(linger));
                    if !idle {
                        return;
                    }
                }
            }
            let Some(back) = app.role_named(&back).cloned() else {
                return;
            };
            log("return", json!({"from": role.name, "to": back.name}));
            let _s = app.switch.lock().await;
            if let Err(GateError::Busy(m) | GateError::Bad(_, m)) = app.start(&back).await {
                log("return_failed", json!({"to": back.name, "error": m}));
            }
        });
    }
}

struct InflightGuard(Arc<AtomicUsize>);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn chat(State(app): State<Shared>, Json(mut body): Json<Value>) -> Response {
    let streaming = body["stream"].as_bool().unwrap_or(false);
    let asked = body["model"].as_str().unwrap_or("").to_string();
    match chat_inner(&app, &mut body).await {
        Ok(r) => r,
        // Agent clients (Hermes, the OpenAI SDK) retry a 503 for minutes. With busy_reply on,
        // "busy" comes back at once as the assistant's answer, so a person sees why right away.
        Err(GateError::Busy(m)) if app.cfg.busy_reply => {
            log("busy", json!({"message": m, "reply": true}));
            busy_reply(
                &asked,
                &format!("[hermes-gate] GPUs busy, no reply from the model: {m}"),
                streaming,
            )
        }
        Err(e) => e.into_response(),
    }
}

fn busy_reply(model: &str, text: &str, streaming: bool) -> Response {
    let id = format!("busy-{}", chrono::Utc::now().timestamp_millis());
    let created = chrono::Utc::now().timestamp();
    if streaming {
        let chunks = [
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": null}]}),
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        ];
        let mut sse = String::new();
        for c in chunks {
            sse.push_str(&format!("data: {c}\n\n"));
        }
        sse.push_str("data: [DONE]\n\n");
        let mut r = Response::new(Body::from(sse));
        r.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        r.headers_mut()
            .insert("x-hermes-gate", HeaderValue::from_static("busy"));
        return r;
    }
    let mut r = Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}))
    .into_response();
    r.headers_mut()
        .insert("x-hermes-gate", HeaderValue::from_static("busy"));
    r
}

async fn chat_inner(app: &Shared, body: &mut Value) -> Result<Response, GateError> {
    let asked = body["model"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| app.cfg.default_role.clone())
        .unwrap_or_default();
    let role = app
        .role(&asked)
        .or_else(|| {
            app.cfg
                .default_role
                .as_deref()
                .and_then(|d| app.role_named(d))
        })
        .cloned()
        .ok_or_else(|| GateError::Bad(StatusCode::NOT_FOUND, format!("no role {asked}")))?;
    let target = app.ensure(&role).await?;
    if let Some(o) = body.as_object_mut() {
        o.insert("model".into(), Value::String(target.model.clone()));
        for (k, v) in &target.defaults {
            o.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    let streaming = body["stream"].as_bool().unwrap_or(false);
    log(
        "chat",
        json!({"asked": asked, "role": target.name, "model": target.model, "stream": streaming,
               "messages": body["messages"].as_array().map_or(0, Vec::len),
               "tools": body["tools"].as_array().map_or(0, Vec::len)}),
    );
    let guard = app.begin(&target).await;
    let url = format!("{}/chat/completions", target.upstream.trim_end_matches('/'));
    let resp =
        app.http.post(&url).json(&body).send().await.map_err(|e| {
            GateError::Bad(StatusCode::BAD_GATEWAY, format!("{}: {e}", target.name))
        })?;
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or(HeaderValue::from_static("application/json"));
    let app2 = app.clone();
    let tr = target.clone();
    let stream = resp.bytes_stream().map(move |c| {
        let _keep = &guard;
        c.map_err(std::io::Error::other)
    });
    // Once the body is fully sent, the guard drops; schedule the linger check then.
    let stream = stream.chain(futures::stream::once(async move {
        app2.schedule_return(tr);
        Ok(bytes::Bytes::new())
    }));
    let mut r = Response::new(Body::from_stream(stream));
    *r.status_mut() = status;
    r.headers_mut().insert(header::CONTENT_TYPE, ctype);
    if streaming {
        r.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    }
    Ok(r)
}

async fn models(State(app): State<Shared>) -> Json<Value> {
    let mut data = vec![];
    for r in &app.cfg.roles {
        data.push(json!({
            "id": r.name, "object": "model", "owned_by": "3090-server",
            "description": r.description, "engine_model": r.model, "runtime": r.runtime,
            "cards": r.cards, "up": app.healthy(r).await,
            "context_length": r.context_length,
        }));
    }
    Json(json!({"object": "list", "data": data}))
}

async fn status(State(app): State<Shared>) -> Json<Value> {
    let st = app.sched.status().await.ok();
    let mut roles = vec![];
    for r in &app.cfg.roles {
        let u = app.usage.lock().await;
        let x = u.get(&r.name);
        roles.push(json!({
            "role": r.name, "runtime": r.runtime, "up": app.healthy(r).await,
            "sched_state": st.as_ref().map(|s| Sched::rt_state(s, &r.runtime)),
            "inflight": x.map_or(0, |x| x.inflight.load(Ordering::SeqCst)),
            "idle_secs": x.and_then(|x| x.last_used).map(|t| t.elapsed().as_secs()),
        }));
    }
    Json(json!({"roles": roles, "holds": st.as_ref().map(|s| s["holds"].clone())}))
}

#[tokio::main]
async fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("HERMES_GATE_CONFIG").ok())
        .unwrap_or_else(|| "/etc/hermes/gate.toml".into());
    let cfg: Config =
        toml::from_str(&std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?)
            .with_context(|| format!("parse {path}"))?;
    let app = Arc::new(App {
        sched: Sched::new(cfg.admin_socket.clone()),
        http: reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()?,
        probe: reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()?,
        switch: Mutex::new(()),
        usage: Mutex::new(HashMap::new()),
        cfg: cfg.clone(),
    });
    let router = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/status", get(status))
        .route("/health", get(|| async { "ok" }))
        .layer(axum::extract::DefaultBodyLimit::max(64 << 20))
        .with_state(app);
    log(
        "listen",
        json!({"addr": cfg.listen, "roles": cfg.roles.iter().map(|r| &r.name).collect::<Vec<_>>()}),
    );
    axum::serve(tokio::net::TcpListener::bind(&cfg.listen).await?, router).await?;
    Ok(())
}
