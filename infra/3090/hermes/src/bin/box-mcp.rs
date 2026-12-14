//! box-mcp: the 3090 box's own tools for Hermes, over MCP (streamable HTTP, 127.0.0.1:8410/mcp).
//!
//! Toolsets (phase 1):
//!   gpu   box_status, gpu_lease, gpu_release, runtime_use, runtime_stop   (kiri-sched, --by hermes-tools, never --force)
//!   jobs  job_status, job_wait, job_cancel, job_list   (GPU/slow tools return a job id; outputs in /box/exchange/hermes/jobs/<id>/)
//!   image image_generate   (ComfyUI one-card runtime, Krea 2 turbo, 8 steps, 1.4 MP)
//!   voice speak (Breeze-TTS-2), transcribe (Qwen3-ASR-1.7B) - CPU builds in the image, no GPU needed
//!   files exchange_ls, exchange_read, exchange_write   (only under /box/exchange)
//!   ops   logs, disk, temps, runtime_health

use anyhow::{Context, Result, anyhow, bail};
use hermes_box::{log, sched::Sched};
use rmcp::{
    ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars, tool, tool_handler, tool_router,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{process::Command, sync::Mutex};

// ---------- settings (env) ----------

#[derive(Clone)]
struct Settings {
    exchange: PathBuf,
    jobs_dir: PathBuf,
    by: String,
    comfy_runtimes: Vec<(String, String)>, // (runtime, base url)
    comfy_out: PathBuf,
    comfy_hold_min: u64,
    breeze_cli: String,
    breeze_model: String,
    breeze_url: Option<String>,
    asr_cli: String,
    asr_model: String,
    threads: String,
}

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

impl Settings {
    fn from_env() -> Self {
        let exchange = PathBuf::from(env("BOX_EXCHANGE", "/box/exchange"));
        Self {
            jobs_dir: PathBuf::from(env("BOX_JOBS", "/box/exchange/hermes/jobs")),
            exchange,
            by: env("BOX_MCP_BY", "hermes-tools"),
            comfy_runtimes: env(
                "BOX_COMFY",
                "comfyui-1a=http://127.0.0.1:8288,comfyui-1b=http://127.0.0.1:8289,comfyui=http://127.0.0.1:8188",
            )
            .split(',')
            .filter_map(|p| p.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())))
            .collect(),
            comfy_out: PathBuf::from(env("BOX_COMFY_OUT", "/box/exchange/comfyui/out")),
            comfy_hold_min: env("BOX_COMFY_HOLD_MIN", "15").parse().unwrap_or(15),
            breeze_cli: env("BREEZE_CLI", "/opt/voice/bin/breeze-cli"),
            breeze_model: env("BREEZE_MODEL", "/models/breeze/breeze-tts-2-q4_k.gguf"),
            breeze_url: std::env::var("BREEZE_URL").ok().filter(|s| !s.is_empty()),
            asr_cli: env("ASR_CLI", "/opt/voice/bin/transcribe-cli"),
            asr_model: env("ASR_MODEL", "/models/stt/qwen3-asr-1.7b/Qwen3-ASR-1.7B-Q8_0.gguf"),
            threads: env("VOICE_THREADS", "24"),
        }
    }
}

// ---------- jobs ----------

#[derive(Clone, Serialize, Deserialize, Debug)]
struct Job {
    id: String,
    kind: String,
    state: String, // queued | running | done | failed | cancelled
    created: String,
    finished: Option<String>,
    dir: String,
    outputs: Vec<String>,
    result: Value,
    error: Option<String>,
}

#[derive(Default)]
struct Jobs {
    jobs: HashMap<String, Job>,
    handles: HashMap<String, tokio::task::AbortHandle>,
}

#[derive(Clone)]
pub struct BoxMcp {
    s: Arc<Settings>,
    sched: Sched,
    http: reqwest::Client,
    jobs: Arc<Mutex<Jobs>>,
    /// CPU voice engines load ~2.6 GB each and use every thread they get: one at a time
    /// (parallel runs only add memory pressure; three at once hit the 8 GB cap).
    voice: Arc<tokio::sync::Semaphore>,
    tool_router: ToolRouter<Self>,
}

fn ok(v: Value) -> String {
    serde_json::to_string_pretty(&v).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
}
fn err(e: anyhow::Error) -> String {
    ok(json!({"error": format!("{e:#}")}))
}
fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}

// ---------- argument types ----------

#[derive(Deserialize, schemars::JsonSchema)]
pub struct Empty {}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct RuntimeArgs {
    /// kiri-sched runtime name (see box_status), e.g. comfyui-1a, inkling, qwen3-tts.
    pub runtime: String,
    /// Minutes to keep it (default 15).
    pub minutes: Option<u64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct ReleaseArgs {
    /// Runtime whose hermes hold to end; omit to end all holds hermes-tools has.
    pub runtime: Option<String>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct JobArgs {
    /// Job id returned by a GPU/slow tool.
    pub id: String,
    /// job_wait only: seconds to wait (default 120, max 1800).
    pub secs: Option<u64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct ImageArgs {
    /// What to draw.
    pub prompt: String,
    /// Width in px (default 1480; 1.4 MP 3:2). Use 992x1480 for portrait, 1184x1184 square.
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Sampling steps (default 8).
    pub steps: Option<u32>,
    pub seed: Option<u64>,
    /// Seconds to wait for the result before returning just the job id (default 240, 0 = return at once).
    pub wait_secs: Option<u64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct SpeakArgs {
    /// Text to say (English works best; Breeze-TTS-2).
    pub text: String,
    /// Voice direction, e.g. "A warm, calm female voice." (default "Speak clearly and naturally.")
    pub instruction: Option<String>,
    pub seed: Option<u64>,
    /// Seconds to wait for the audio before returning just the job id (default 180).
    pub wait_secs: Option<u64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct TranscribeArgs {
    /// Audio file under /box/exchange (any format ffmpeg reads).
    pub path: String,
    /// Language code like "en" or "zh" (default: auto-detect).
    pub language: Option<String>,
    pub wait_secs: Option<u64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct PathArgs {
    /// Path under /box/exchange (absolute, or relative to it).
    pub path: String,
    /// exchange_read: byte offset (default 0).
    pub offset: Option<u64>,
    /// exchange_read: max bytes (default 20000).
    pub max_bytes: Option<u64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct WriteArgs {
    /// Path under /box/exchange (absolute, or relative to it). Parent dirs are created.
    pub path: String,
    pub content: String,
    /// Append instead of overwrite.
    pub append: Option<bool>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct LogsArgs {
    /// A systemd unit (kiri-sched, kiri-stack@research, ...) or a container name (rt-research, rt-inkling, ...).
    pub target: String,
    /// Lines (default 80, max 2000).
    pub lines: Option<u64>,
    /// journalctl --since, e.g. "1 hour ago".
    pub since: Option<String>,
}

// ---------- helpers ----------

impl BoxMcp {
    fn new(s: Settings) -> Self {
        Self {
            sched: Sched::new(env("KIRI_SCHED_SOCKET", "/run/kiri-sched/admin.sock")),
            http: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(120))
                .build()
                .expect("http client"),
            jobs: Arc::new(Mutex::new(Jobs::default())),
            voice: Arc::new(tokio::sync::Semaphore::new(1)),
            s: Arc::new(s),
            tool_router: Self::tool_router(),
        }
    }

    /// Resolves a path and refuses anything outside /box/exchange.
    fn exch(&self, p: &str) -> Result<PathBuf> {
        let p = Path::new(p);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.s.exchange.join(p)
        };
        let mut clean = PathBuf::new();
        for c in full.components() {
            match c {
                std::path::Component::ParentDir => {
                    clean.pop();
                }
                std::path::Component::CurDir => {}
                c => clean.push(c),
            }
        }
        // Follow symlinks for the part that exists.
        let mut probe = clean.clone();
        while !probe.exists() && probe.pop() {}
        let real = probe.canonicalize().unwrap_or(probe.clone());
        let root = self
            .s
            .exchange
            .canonicalize()
            .unwrap_or(self.s.exchange.clone());
        if !clean.starts_with(&self.s.exchange) || !real.starts_with(&root) {
            bail!(
                "{} is outside {}",
                clean.display(),
                self.s.exchange.display()
            );
        }
        Ok(clean)
    }

    async fn new_job(&self, kind: &str) -> Result<Job> {
        let id = format!(
            "{}-{}-{:04x}",
            chrono::Utc::now().format("%Y%m%d-%H%M%S"),
            kind,
            rand_u16()
        );
        let dir = self.s.jobs_dir.join(&id);
        tokio::fs::create_dir_all(&dir).await?;
        let job = Job {
            id: id.clone(),
            kind: kind.into(),
            state: "running".into(),
            created: now(),
            finished: None,
            dir: dir.to_string_lossy().into(),
            outputs: vec![],
            result: Value::Null,
            error: None,
        };
        self.save(&job).await;
        self.jobs.lock().await.jobs.insert(id, job.clone());
        Ok(job)
    }

    async fn save(&self, job: &Job) {
        let p = Path::new(&job.dir).join("job.json");
        let _ = tokio::fs::write(p, serde_json::to_vec_pretty(job).unwrap_or_default()).await;
    }

    async fn finish(&self, id: &str, r: Result<(Vec<String>, Value)>) {
        let mut g = self.jobs.lock().await;
        let Some(j) = g.jobs.get_mut(id) else { return };
        if j.state == "cancelled" {
            return;
        }
        j.finished = Some(now());
        match r {
            Ok((outs, res)) => {
                j.state = "done".into();
                j.outputs = outs;
                j.result = res;
            }
            Err(e) => {
                j.state = "failed".into();
                j.error = Some(format!("{e:#}"));
            }
        }
        let j = j.clone();
        g.handles.remove(id);
        drop(g);
        log(
            "job",
            json!({"id": j.id, "kind": j.kind, "state": j.state, "error": j.error}),
        );
        self.save(&j).await;
    }

    /// Runs `fut` as a job; waits up to `wait` seconds and returns the job (done or still running).
    async fn spawn_job<F>(&self, kind: &str, wait: u64, f: impl FnOnce(Self, Job) -> F) -> String
    where
        F: std::future::Future<Output = Result<(Vec<String>, Value)>> + Send + 'static,
    {
        let job = match self.new_job(kind).await {
            Ok(j) => j,
            Err(e) => return err(e),
        };
        let me = self.clone();
        let fut = f(self.clone(), job.clone());
        let id = job.id.clone();
        let h = tokio::spawn(async move {
            let r = fut.await;
            me.finish(&id, r).await;
        });
        self.jobs
            .lock()
            .await
            .handles
            .insert(job.id.clone(), h.abort_handle());
        self.wait_job(&job.id, wait).await
    }

    async fn wait_job(&self, id: &str, secs: u64) -> String {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(secs.min(1800));
        loop {
            let j = self.jobs.lock().await.jobs.get(id).cloned();
            let Some(j) = j else {
                // maybe from an earlier run of box-mcp: read job.json
                let p = self.s.jobs_dir.join(id).join("job.json");
                return match tokio::fs::read(&p).await {
                    Ok(b) => String::from_utf8_lossy(&b).to_string(),
                    Err(_) => err(anyhow!("no job {id}")),
                };
            };
            if j.state != "running" || tokio::time::Instant::now() >= deadline {
                let mut v = serde_json::to_value(&j).unwrap_or_default();
                if j.state == "running" {
                    v["note"] = json!("still running: call job_wait with this id");
                }
                return ok(v);
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    // ----- ComfyUI -----

    /// Finds a ready ComfyUI runtime, or takes a free card for one (never evicts others' work).
    async fn comfy(&self) -> Result<(String, String)> {
        for (rt, url) in &self.s.comfy_runtimes {
            if self.up(&format!("{url}/system_stats")).await {
                return Ok((rt.clone(), url.clone()));
            }
        }
        let st = self.sched.status().await?;
        // Only hermes-tools' own holds count as ours: a brain hermes-gate holds (e.g. DeepSeek for
        // research) is not evicted for a picture. The home runtime, idle and unheld, gives way.
        let room = Sched::room(&st, &[], &[&self.s.by], &["maya-deepseek"]);
        if room.usable_cards == 0 {
            bail!(
                "no free GPU card for ComfyUI right now ({}). Nothing was evicted; try again later.",
                room.blockers.join("; ")
            );
        }
        let one_card: Vec<_> = self
            .s
            .comfy_runtimes
            .iter()
            .filter(|(rt, _)| rt != "comfyui")
            .collect();
        let mut last = anyhow!("no comfy runtime configured");
        for (rt, url) in one_card {
            match self
                .sched
                .use_rt(rt, self.s.comfy_hold_min, &self.s.by)
                .await
            {
                Ok(_) => {
                    for _ in 0..200 {
                        if self.up(&format!("{url}/system_stats")).await {
                            return Ok((rt.clone(), url.clone()));
                        }
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    }
                    bail!("{rt} did not come up in 10 minutes");
                }
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    async fn up(&self, url: &str) -> bool {
        matches!(self.http.get(url).timeout(Duration::from_secs(3)).send().await, Ok(r) if r.status().is_success())
    }

    async fn run_image(&self, job: Job, a: ImageArgs) -> Result<(Vec<String>, Value)> {
        let (rt, base) = self.comfy().await?;
        let (w, h) = (a.width.unwrap_or(1480), a.height.unwrap_or(992));
        let seed = a.seed.unwrap_or_else(|| rand_u16() as u64 * 65_537 + 17);
        let prefix = format!("hermes/{}", job.id);
        let graph = json!({
          "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "krea2_turbo_int8_convrot.safetensors", "weight_dtype": "default"}},
          "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "krea2", "device": "default"}},
          "vae":  {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
          "pos":  {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": a.prompt}},
          "neg":  {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}},
          "lat":  {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
          "samp": {"class_type": "KSampler", "inputs": {"model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                    "latent_image": ["lat", 0], "seed": seed, "steps": a.steps.unwrap_or(8), "cfg": 1.0,
                    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
          "dec":  {"class_type": "VAEDecode", "inputs": {"samples": ["samp", 0], "vae": ["vae", 0]}},
          "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix}}
        });
        let r: Value = self
            .http
            .post(format!("{base}/prompt"))
            .json(&json!({"prompt": graph, "client_id": "hermes"}))
            .send()
            .await?
            .json()
            .await?;
        let pid = r["prompt_id"]
            .as_str()
            .ok_or_else(|| anyhow!("ComfyUI refused the prompt: {r}"))?
            .to_string();
        let t0 = std::time::Instant::now();
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let hist: Value = self
                .http
                .get(format!("{base}/history/{pid}"))
                .send()
                .await?
                .json()
                .await
                .unwrap_or(Value::Null);
            let entry = &hist[&pid];
            if entry.is_object() {
                if entry["status"]["status_str"] == "error" {
                    bail!("ComfyUI error: {}", entry["status"]);
                }
                let mut outs = vec![];
                for node in entry["outputs"].as_object().into_iter().flatten() {
                    for img in node.1["images"].as_array().into_iter().flatten() {
                        let sub = img["subfolder"].as_str().unwrap_or("");
                        let name = img["filename"].as_str().unwrap_or("");
                        let src = self.s.comfy_out.join(sub).join(name);
                        let dst = Path::new(&job.dir).join(name);
                        if tokio::fs::copy(&src, &dst).await.is_ok() {
                            outs.push(dst.to_string_lossy().to_string());
                        } else {
                            // not mounted: fetch it over HTTP
                            let b = self
                                .http
                                .get(format!("{base}/view"))
                                .query(&[
                                    ("filename", name),
                                    ("subfolder", sub),
                                    ("type", "output"),
                                ])
                                .send()
                                .await?
                                .bytes()
                                .await?;
                            tokio::fs::write(&dst, &b).await?;
                            outs.push(dst.to_string_lossy().to_string());
                        }
                    }
                }
                if outs.is_empty() {
                    bail!("ComfyUI finished without images: {}", entry["status"]);
                }
                return Ok((
                    outs,
                    json!({"runtime": rt, "seconds": t0.elapsed().as_secs_f32(), "seed": seed, "width": w, "height": h,
                           "model": "krea2 turbo int8"}),
                ));
            }
            if t0.elapsed() > Duration::from_secs(900) {
                let _ = self.http.post(format!("{base}/interrupt")).send().await;
                bail!("ComfyUI did not finish in 15 minutes");
            }
        }
    }

    // ----- voice -----

    async fn run_speak(&self, job: Job, a: SpeakArgs) -> Result<(Vec<String>, Value)> {
        let out = Path::new(&job.dir).join("speech.wav");
        let ins = a
            .instruction
            .unwrap_or_else(|| "Speak clearly and naturally.".into());
        let seed = a.seed.unwrap_or(42).to_string();
        let t0 = std::time::Instant::now();
        // A GPU Breeze server, if one is up, is much faster; else the CPU build.
        if let Some(url) = &self.s.breeze_url
            && self.up(&format!("{url}/health")).await
        {
            let r = self
                .http
                .post(format!("{url}/v1/audio/speech"))
                .timeout(Duration::from_secs(600))
                .form(&[
                    ("text", a.text.as_str()),
                    ("instruction", ins.as_str()),
                    ("seed", seed.as_str()),
                ])
                .send()
                .await?;
            if r.status().is_success() {
                let sr: u32 = r
                    .headers()
                    .get("x-sample-rate")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(24_000);
                let pcm = r.bytes().await?;
                tokio::fs::write(&out, wav_s16(&pcm, sr)).await?;
                return Ok((
                    vec![out.to_string_lossy().into()],
                    json!({"engine": "breeze-tts-2 (gpu server)", "seconds": t0.elapsed().as_secs_f32()}),
                ));
            }
        }
        let _slot = self.voice.acquire().await?;
        let o = Command::new(&self.s.breeze_cli)
            .args([
                &self.s.breeze_model,
                "--cpu",
                "--text",
                &a.text,
                "--instruction",
                &ins,
                "--seed",
                &seed,
                "--output",
            ])
            .arg(&out)
            .env("OMP_NUM_THREADS", &self.s.threads)
            .kill_on_drop(true)
            .output()
            .await
            .context("run breeze-cli")?;
        if !o.status.success() || !out.exists() {
            bail!(
                "breeze-cli failed ({}): {}{}",
                o.status,
                tail(&o.stderr, 600),
                tail(&o.stdout, 300)
            );
        }
        Ok((
            vec![out.to_string_lossy().into()],
            json!({"engine": "breeze-tts-2 q4_k (cpu)", "seconds": t0.elapsed().as_secs_f32(),
                   "log": tail(&o.stdout, 200)}),
        ))
    }

    async fn run_transcribe(&self, job: Job, a: TranscribeArgs) -> Result<(Vec<String>, Value)> {
        let src = self.exch(&a.path)?;
        let wav = Path::new(&job.dir).join("input-16k.wav");
        let f = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-y", "-i"])
            .arg(&src)
            .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
            .arg(&wav)
            .output()
            .await
            .context("run ffmpeg")?;
        if !f.status.success() {
            bail!("ffmpeg: {}", tail(&f.stderr, 600));
        }
        let t0 = std::time::Instant::now();
        let mut cmd = Command::new(&self.s.asr_cli);
        cmd.args([
            "-m",
            &self.s.asr_model,
            "--backend",
            "cpu",
            "--threads",
            &self.s.threads,
            "-q",
        ]);
        if let Some(l) = &a.language {
            cmd.args(["-l", l]);
        }
        let _slot = self.voice.acquire().await?;
        let o = cmd
            .arg(&wav)
            .kill_on_drop(true)
            .output()
            .await
            .context("run transcribe-cli")?;
        if !o.status.success() {
            bail!(
                "transcribe-cli failed ({}): {}",
                o.status,
                tail(&o.stderr, 800)
            );
        }
        let raw = String::from_utf8_lossy(&o.stdout).to_string();
        // transcribe-cli prints a report; the transcript is the "text:" line(s).
        let picked: Vec<&str> = raw
            .lines()
            .filter_map(|l| l.trim_start().strip_prefix("text: "))
            .collect();
        let text = if picked.is_empty() {
            raw.trim().to_string()
        } else {
            picked.join("\n")
        };
        let txt = Path::new(&job.dir).join("transcript.txt");
        tokio::fs::write(&txt, &text).await?;
        let _ = tokio::fs::remove_file(&wav).await;
        Ok((
            vec![txt.to_string_lossy().into()],
            json!({"text": text, "engine": "qwen3-asr-1.7b q8_0 (cpu)", "seconds": t0.elapsed().as_secs_f32()}),
        ))
    }
}

fn tail(b: &[u8], n: usize) -> String {
    let s = String::from_utf8_lossy(b);
    let start = s.char_indices().rev().nth(n).map_or(0, |(i, _)| i);
    s[start..].to_string()
}

fn rand_u16() -> u16 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    (t ^ (t >> 16) ^ std::process::id()) as u16
}

fn wav_s16(pcm: &[u8], sr: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(pcm.len() + 44);
    let len = pcm.len() as u32;
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + len).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&sr.to_le_bytes());
    v.extend_from_slice(&(sr * 2).to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&len.to_le_bytes());
    v.extend_from_slice(pcm);
    v
}

async fn sh(cmd: &str, args: &[&str]) -> String {
    match Command::new(cmd).args(args).output().await {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).to_string();
            // docker logs replays the container's stderr on stderr; keep both.
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            s
        }
        Err(e) => format!("({cmd}: {e})"),
    }
}

// ---------- tools ----------

#[tool_router]
impl BoxMcp {
    // gpu
    #[tool(
        description = "What the GPUs are doing: kiri-sched status (which runtime holds each of the two RTX 3090 cards, holds and who owns them, every runtime's state). Check this before any GPU work. Rules: one big model at a time; never evict someone else's held work.",
        annotations(read_only_hint = true)
    )]
    async fn box_status(&self, Parameters(_): Parameters<Empty>) -> String {
        match self.sched.status().await {
            Ok(s) => {
                let rts: Vec<Value> = s["runtimes"].as_array().into_iter().flatten()
                    .filter(|r| r["state"] != "stopped")
                    .map(|r| json!({"name": r["name"], "state": r["state"], "cards": r["cards"], "inflight": r["inflight"]}))
                    .collect();
                let all: Vec<Value> = s["runtimes"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|r| {
                        json!(format!(
                            "{} ({} card{})",
                            r["name"].as_str().unwrap_or(""),
                            r["needs_cards"],
                            if r["needs_cards"] == 1 { "" } else { "s" }
                        ))
                    })
                    .collect();
                ok(
                    json!({"gpus": s["gpus"], "holds": s["holds"], "fault": s["fault"], "active_runtimes": rts,
                          "all_runtimes": all, "home": s["home"]}),
                )
            }
            Err(e) => err(e),
        }
    }

    #[tool(
        description = "Hold a kiri-sched GPU runtime for N minutes (starts it if needed, as hermes-tools; never forced). Refused (409) if someone else's hold is in the way: then report busy, do not retry in a loop."
    )]
    async fn gpu_lease(&self, Parameters(a): Parameters<RuntimeArgs>) -> String {
        match self
            .sched
            .hold(&a.runtime, Some(a.minutes.unwrap_or(15)), &self.s.by)
            .await
        {
            Ok(v) => ok(v),
            Err(e) => err(e),
        }
    }

    #[tool(
        description = "End hermes-tools' GPU holds (one runtime, or all of them). Never touches anyone else's hold."
    )]
    async fn gpu_release(&self, Parameters(a): Parameters<ReleaseArgs>) -> String {
        match self.sched.release(a.runtime.as_deref(), &self.s.by).await {
            Ok(v) => ok(v),
            Err(e) => err(e),
        }
    }

    #[tool(
        description = "Switch to a runtime now and keep it at least N minutes after it is ready (kiri-sched use, as hermes-tools, never forced). Returns at once; use runtime_health or box_status to see when it is ready. Refused if it would replace someone else's hold."
    )]
    async fn runtime_use(&self, Parameters(a): Parameters<RuntimeArgs>) -> String {
        match self
            .sched
            .use_rt(&a.runtime, a.minutes.unwrap_or(15), &self.s.by)
            .await
        {
            Ok(v) => ok(v),
            Err(e) => err(e),
        }
    }

    #[tool(
        description = "Let a runtime hermes-tools started go: ends hermes-tools' hold on it so kiri-sched stops it when idle. Does not stop other people's runtimes."
    )]
    async fn runtime_stop(&self, Parameters(a): Parameters<ReleaseArgs>) -> String {
        let Some(rt) = a.runtime else {
            return err(anyhow!("runtime is required"));
        };
        match self.sched.release(Some(&rt), &self.s.by).await {
            Ok(v) => ok(
                json!({"released": v, "note": "kiri-sched stops it once idle (home_after_idle) or when another runtime needs the card"}),
            ),
            Err(e) => err(e),
        }
    }

    // jobs
    #[tool(
        description = "State of a job (running/done/failed/cancelled) with its output files.",
        annotations(read_only_hint = true)
    )]
    async fn job_status(&self, Parameters(a): Parameters<JobArgs>) -> String {
        self.wait_job(&a.id, 0).await
    }

    #[tool(
        description = "Wait for a job to finish (up to secs, default 120) and return it with its output files.",
        annotations(read_only_hint = true)
    )]
    async fn job_wait(&self, Parameters(a): Parameters<JobArgs>) -> String {
        self.wait_job(&a.id, a.secs.unwrap_or(120)).await
    }

    #[tool(description = "Cancel a running job.")]
    async fn job_cancel(&self, Parameters(a): Parameters<JobArgs>) -> String {
        let mut g = self.jobs.lock().await;
        if let Some(h) = g.handles.remove(&a.id) {
            h.abort();
        }
        match g.jobs.get_mut(&a.id) {
            Some(j) if j.state == "running" => {
                j.state = "cancelled".into();
                j.finished = Some(now());
                let j = j.clone();
                drop(g);
                // a ComfyUI job may still be on the GPU: interrupt it
                if j.kind == "image" {
                    for (_, url) in &self.s.comfy_runtimes {
                        let _ = self.http.post(format!("{url}/interrupt")).send().await;
                    }
                }
                self.save(&j).await;
                ok(json!({"cancelled": j.id}))
            }
            Some(j) => ok(json!({"id": j.id, "state": j.state, "note": "not running"})),
            None => err(anyhow!("no job {}", a.id)),
        }
    }

    #[tool(
        description = "Recent jobs (newest first, this run of box-mcp).",
        annotations(read_only_hint = true)
    )]
    async fn job_list(&self, Parameters(_): Parameters<Empty>) -> String {
        let g = self.jobs.lock().await;
        let mut v: Vec<&Job> = g.jobs.values().collect();
        v.sort_by(|a, b| b.created.cmp(&a.created));
        ok(json!(v.iter().take(50).map(|j| json!({"id": j.id, "kind": j.kind, "state": j.state, "outputs": j.outputs, "error": j.error})).collect::<Vec<_>>()))
    }

    // image
    #[tool(
        description = "Generate an image with ComfyUI (Krea 2 turbo int8, 8 steps, 1480x992 = 1.4 MP 3:2 by default) on one GPU card through kiri-sched. Returns the job with the PNG path under /box/exchange/hermes/jobs/<id>/ (waits up to wait_secs, default 240). If no card is free it says who is busy instead of evicting."
    )]
    async fn image_generate(&self, Parameters(a): Parameters<ImageArgs>) -> String {
        let wait = a.wait_secs.unwrap_or(240);
        self.spawn_job("image", wait, move |me, job| async move {
            me.run_image(job, a).await
        })
        .await
    }

    // voice
    #[tool(
        description = "Text to speech with Breeze-TTS-2 (English; a GPU Breeze server if one is up, else the CPU build: ~4-6 s of compute per second of audio, so keep it to a few sentences). Writes speech.wav under /box/exchange/hermes/jobs/<id>/ and returns the job (waits up to wait_secs, default 180)."
    )]
    async fn speak(&self, Parameters(a): Parameters<SpeakArgs>) -> String {
        let wait = a.wait_secs.unwrap_or(180);
        self.spawn_job("speak", wait, move |me, job| async move {
            me.run_speak(job, a).await
        })
        .await
    }

    #[tool(
        description = "Speech to text with Qwen3-ASR-1.7B (CPU) for an audio file under /box/exchange. Returns the text and transcript.txt in the job dir."
    )]
    async fn transcribe(&self, Parameters(a): Parameters<TranscribeArgs>) -> String {
        let wait = a.wait_secs.unwrap_or(300);
        self.spawn_job("transcribe", wait, move |me, job| async move {
            me.run_transcribe(job, a).await
        })
        .await
    }

    // files
    #[tool(
        description = "List a directory under /box/exchange (the box's shared drop folder: research reports, comfyui/out, hermes/jobs, ...).",
        annotations(read_only_hint = true)
    )]
    async fn exchange_ls(&self, Parameters(a): Parameters<PathArgs>) -> String {
        let r: Result<Value> = async {
            let p = self.exch(&a.path)?;
            let mut rd = tokio::fs::read_dir(&p).await.with_context(|| p.display().to_string())?;
            let mut v = vec![];
            while let Some(e) = rd.next_entry().await? {
                let m = e.metadata().await?;
                v.push(json!({"name": e.file_name().to_string_lossy(), "dir": m.is_dir(), "bytes": m.len(),
                    "modified": m.modified().ok().map(|t| chrono::DateTime::<chrono::Utc>::from(t).to_rfc3339())}));
            }
            v.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
            Ok(json!({"path": p, "entries": v}))
        }
        .await;
        r.map_or_else(err, ok)
    }

    #[tool(
        description = "Read a text file under /box/exchange (paged by offset/max_bytes).",
        annotations(read_only_hint = true)
    )]
    async fn exchange_read(&self, Parameters(a): Parameters<PathArgs>) -> String {
        let r: Result<Value> = async {
            let p = self.exch(&a.path)?;
            let b = tokio::fs::read(&p).await.with_context(|| p.display().to_string())?;
            let off = (a.offset.unwrap_or(0) as usize).min(b.len());
            let end = (off + a.max_bytes.unwrap_or(20_000) as usize).min(b.len());
            Ok(json!({"path": p, "size": b.len(), "offset": off, "text": String::from_utf8_lossy(&b[off..end]), "more": end < b.len()}))
        }
        .await;
        r.map_or_else(err, ok)
    }

    #[tool(description = "Write (or append to) a text file under /box/exchange.")]
    async fn exchange_write(&self, Parameters(a): Parameters<WriteArgs>) -> String {
        let r: Result<Value> = async {
            let p = self.exch(&a.path)?;
            if let Some(d) = p.parent() {
                tokio::fs::create_dir_all(d).await?;
            }
            if a.append.unwrap_or(false) {
                use tokio::io::AsyncWriteExt;
                let mut f = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                    .await?;
                f.write_all(a.content.as_bytes()).await?;
            } else {
                tokio::fs::write(&p, &a.content).await?;
            }
            Ok(json!({"written": p, "bytes": a.content.len()}))
        }
        .await;
        r.map_or_else(err, ok)
    }

    // ops
    #[tool(
        description = "Recent logs of a systemd unit (journalctl) or a Kiri container (docker logs), e.g. kiri-sched, kiri-stack@research, rt-research, rt-hermes.",
        annotations(read_only_hint = true)
    )]
    async fn logs(&self, Parameters(a): Parameters<LogsArgs>) -> String {
        if !a
            .target
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.@:".contains(c))
        {
            return err(anyhow!("bad target name"));
        }
        let n = a.lines.unwrap_or(80).min(2000).to_string();
        let out = if a.target.starts_with("rt-") || a.target.starts_with("vcb-") {
            sh("docker", &["logs", "--tail", &n, &a.target]).await
        } else {
            let mut args = vec!["--no-pager", "-o", "short-iso", "-n", &n, "-u", &a.target];
            if let Some(s) = &a.since {
                args.push("--since");
                args.push(s);
            }
            sh("journalctl", &args).await
        };
        ok(json!({"target": a.target, "log": tail(out.as_bytes(), 30_000)}))
    }

    #[tool(
        description = "Disk usage of the box's filesystems (/, /box, /models, /cache, /box/exchange).",
        annotations(read_only_hint = true)
    )]
    async fn disk(&self, Parameters(_): Parameters<Empty>) -> String {
        ok(json!({"df": sh("df", &["-h", "-x", "tmpfs", "-x", "overlay", "-x", "devtmpfs"]).await}))
    }

    #[tool(
        description = "Temperatures (CPU/NVMe/board sensors from /sys) and, if nvidia-smi works here, GPU temperature, power and memory.",
        annotations(read_only_hint = true)
    )]
    async fn temps(&self, Parameters(_): Parameters<Empty>) -> String {
        let mut sensors = vec![];
        if let Ok(mut rd) = tokio::fs::read_dir("/sys/class/hwmon").await {
            while let Ok(Some(e)) = rd.next_entry().await {
                let p = e.path();
                let name = tokio::fs::read_to_string(p.join("name"))
                    .await
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                for i in 1..=16 {
                    if let Ok(t) = tokio::fs::read_to_string(p.join(format!("temp{i}_input"))).await
                    {
                        let label = tokio::fs::read_to_string(p.join(format!("temp{i}_label")))
                            .await
                            .unwrap_or_else(|_| format!("temp{i}"));
                        if let Ok(mc) = t.trim().parse::<f64>() {
                            sensors.push(
                                json!({"chip": name, "label": label.trim(), "c": mc / 1000.0}),
                            );
                        }
                    }
                }
            }
        }
        let gpu = sh("nvidia-smi", &["--query-gpu=index,name,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu", "--format=csv"]).await;
        ok(json!({"sensors": sensors, "gpu": gpu}))
    }

    #[tool(
        description = "Health of the box's services: each kiri-sched runtime's state plus whether the always-on endpoints answer (hermes-gate, research MCP, Playwright MCP, SearXNG, Inkling, DeepSeek, ComfyUI).",
        annotations(read_only_hint = true)
    )]
    async fn runtime_health(&self, Parameters(_): Parameters<Empty>) -> String {
        let checks = [
            ("hermes-gate", "http://127.0.0.1:8400/health"),
            ("research-mcp", "http://127.0.0.1:8790/healthz"),
            ("searxng", "http://127.0.0.1:8888/"),
            ("inkling :8180", "http://127.0.0.1:8180/v1/models"),
            ("deepseek/maya :8080", "http://127.0.0.1:8080/health"),
            ("qwen4 :8182", "http://127.0.0.1:8182/v1/models"),
            ("comfyui :8188", "http://127.0.0.1:8188/system_stats"),
            ("comfyui-1a :8288", "http://127.0.0.1:8288/system_stats"),
            ("comfyui-1b :8289", "http://127.0.0.1:8289/system_stats"),
        ];
        let mut v = serde_json::Map::new();
        for (n, u) in checks {
            v.insert(n.into(), json!(self.up(u).await));
        }
        // Playwright MCP answers 4xx to a bare GET; any HTTP answer means it is up.
        v.insert(
            "playwright-mcp".into(),
            json!(
                self.http
                    .get("http://127.0.0.1:8931/mcp")
                    .timeout(Duration::from_secs(3))
                    .send()
                    .await
                    .is_ok()
            ),
        );
        let sched = self.sched.status().await.map(|s| {
            s["runtimes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| r["state"] != "stopped")
                .map(|r| json!({"name": r["name"], "state": r["state"]}))
                .collect::<Vec<_>>()
        });
        ok(json!({"endpoints": v, "kiri_sched_active": sched.map_err(|e| e.to_string())}))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for BoxMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(rmcp::model::Implementation::new("box", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Tools of Cody's 3090 box (2x RTX 3090, Threadripper, 128 GB). GPU work goes through kiri-sched: check box_status first, \
                 never evict others' held work, one big model at a time. Slow tools (image_generate, speak, transcribe) return a job; \
                 files land in /box/exchange/hermes/jobs/<id>/. Share results by their path.",
            )
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let addr = std::env::args()
        .nth(1)
        .unwrap_or_else(|| env("BOX_MCP_LISTEN", "127.0.0.1:8410"));
    let s = Settings::from_env();
    tokio::fs::create_dir_all(&s.jobs_dir).await.ok();
    let server = BoxMcp::new(s);
    use rmcp::transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    };
    let svc: StreamableHttpService<BoxMcp, LocalSessionManager> = StreamableHttpService::new(
        move || Ok(server.clone()),
        Default::default(),
        StreamableHttpServerConfig::default(),
    );
    let router = axum::Router::new()
        .nest_service("/mcp", svc)
        .route("/healthz", axum::routing::get(|| async { "ok" }));
    log("listen", json!({"addr": addr}));
    axum::serve(tokio::net::TcpListener::bind(&addr).await?, router).await?;
    Ok(())
}
