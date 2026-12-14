//! A small kiri-sched client over its admin socket (/run/kiri-sched/admin.sock).
//!
//! The admin socket is what the `kiri-sched` CLI uses; it honours `by=NAME`, so every
//! hold this crate takes shows up as `admin-socket:hermes…` in `kiri-sched status`.
//! Never passes `force`: a `use` that would replace someone else's hold is refused
//! by the scheduler with 409, and we report that as "busy".

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

#[derive(Clone, Debug)]
pub struct Sched {
    pub socket: String,
}

/// What the box looks like to one caller (`ours` = runtimes this caller may replace).
#[derive(Debug, Default)]
pub struct Room {
    /// Cards that are free, or held only by one of `ours`.
    pub usable_cards: usize,
    /// Human-readable reasons the other cards are taken.
    pub blockers: Vec<String>,
}

impl Sched {
    pub fn new(socket: impl Into<String>) -> Self {
        Self {
            socket: socket.into(),
        }
    }

    async fn call(&self, method: &str, path: &str) -> Result<(u16, Value)> {
        let fut = async {
            let mut s = UnixStream::connect(&self.socket)
                .await
                .with_context(|| format!("connect {}", self.socket))?;
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: kiri-sched\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            s.write_all(req.as_bytes()).await?;
            let mut buf = Vec::new();
            s.read_to_end(&mut buf).await?;
            parse_http(&buf)
        };
        tokio::time::timeout(Duration::from_secs(30), fut)
            .await
            .map_err(|_| anyhow!("kiri-sched {method} {path}: timeout"))?
    }

    pub async fn status(&self) -> Result<Value> {
        let (code, v) = self.call("GET", "/box/status").await?;
        if code != 200 {
            bail!("kiri-sched status: HTTP {code}: {v}");
        }
        Ok(v)
    }

    /// `kiri-sched use RT MIN --by BY` (never --force). Err(..) carries the scheduler's reason.
    pub async fn use_rt(&self, rt: &str, minutes: u64, by: &str) -> Result<Value> {
        let (code, v) = self
            .call("POST", &format!("/box/use/{rt}?minutes={minutes}&by={by}"))
            .await?;
        if code != 200 {
            bail!("kiri-sched refused use {rt} (HTTP {code}): {}", err_msg(&v));
        }
        Ok(v)
    }

    pub async fn hold(&self, rt: &str, minutes: Option<u64>, by: &str) -> Result<Value> {
        let q = match minutes {
            Some(m) => format!("/box/hold/{rt}?minutes={m}&by={by}"),
            None => format!("/box/hold/{rt}?by={by}"),
        };
        let (code, v) = self.call("POST", &q).await?;
        if code != 200 {
            bail!(
                "kiri-sched refused hold {rt} (HTTP {code}): {}",
                err_msg(&v)
            );
        }
        Ok(v)
    }

    /// Releases this caller's own holds (`rt` = only that runtime's).
    pub async fn release(&self, rt: Option<&str>, by: &str) -> Result<Value> {
        let p = match rt {
            Some(rt) => format!("/box/release/{rt}?by={by}"),
            None => format!("/box/release?by={by}"),
        };
        let (code, v) = self.call("POST", &p).await?;
        if code != 200 {
            bail!("kiri-sched refused release (HTTP {code}): {}", err_msg(&v));
        }
        Ok(v)
    }

    /// State of one runtime ("ready", "starting", "stopped", ...).
    pub fn rt_state(status: &Value, rt: &str) -> String {
        status["runtimes"]
            .as_array()
            .and_then(|a| a.iter().find(|r| r["name"] == rt))
            .and_then(|r| r["state"].as_str())
            .unwrap_or("unknown")
            .to_string()
    }

    /// Cards of one runtime, if it holds any.
    pub fn rt_cards(status: &Value, rt: &str) -> Vec<u64> {
        status["gpus"]
            .as_array()
            .map(|g| {
                g.iter()
                    .filter(|c| c["runtime"] == rt)
                    .filter_map(|c| c["card"].as_u64())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// How many cards a caller could take without evicting anyone else's work.
    /// A card counts as usable when it is free, or its runtime is one of `ours`, or its
    /// runtime is idle (no request in flight) with no hold on it and is in `idle_ok`.
    pub fn room(status: &Value, ours: &[&str], our_by: &[&str], idle_ok: &[&str]) -> Room {
        let mut room = Room::default();
        let until_of = |rt: &str| -> String {
            status["holds"]
                .as_array()
                .and_then(|a| a.iter().find(|h| h["rt"] == rt))
                .and_then(|h| h["until"].as_i64())
                .and_then(chrono::DateTime::from_timestamp_millis)
                .map(|t| format!(" until {} UTC", t.format("%H:%M")))
                .unwrap_or_default()
        };
        let holds: Vec<(String, String)> = status["holds"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|h| {
                        (
                            h["rt"].as_str().unwrap_or("").to_string(),
                            h["by"].as_str().unwrap_or("").to_string(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let is_our_by = |by: &str| {
            our_by
                .iter()
                .any(|o| by == *o || by.strip_prefix("admin-socket:") == Some(*o))
        };
        let runtime = |name: &str| {
            status["runtimes"]
                .as_array()
                .and_then(|a| a.iter().find(|r| r["name"] == name))
                .cloned()
                .unwrap_or(Value::Null)
        };
        for card in status["gpus"].as_array().cloned().unwrap_or_default() {
            let rt = card["runtime"].as_str().unwrap_or("");
            let idx = card["card"].as_u64().unwrap_or(0);
            if rt.is_empty() {
                room.usable_cards += 1;
                continue;
            }
            let foreign_hold = holds.iter().find(|(hrt, by)| hrt == rt && !is_our_by(by));
            if let Some((_, by)) = foreign_hold {
                room.blockers
                    .push(format!("card {idx}: {rt} held by {by}{}", until_of(rt)));
                continue;
            }
            if ours.contains(&rt) {
                room.usable_cards += 1;
                continue;
            }
            let r = runtime(rt);
            let inflight = r["inflight"].as_u64().unwrap_or(0);
            let state = r["state"].as_str().unwrap_or("?");
            // kiri-sched itself hands an idle, unheld runtime's cards to the next caller, so
            // only work in flight (or a hold, handled above) blocks. `idle_ok` is kept for
            // runtimes that may also be taken while not "ready" (e.g. stuck starting).
            let idle = inflight == 0 && (state == "ready" || idle_ok.contains(&rt));
            if idle {
                room.usable_cards += 1;
            } else {
                room.blockers.push(format!(
                    "card {idx}: {rt} is {state} with {inflight} request(s) in flight"
                ));
            }
        }
        if let Some(f) = status.get("fault").filter(|f| !f.is_null()) {
            room.blockers.push(format!("kiri-sched fault: {f}"));
            room.usable_cards = 0;
        }
        room
    }
}

fn err_msg(v: &Value) -> String {
    v["error"]["message"]
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| v.to_string())
}

/// Minimal HTTP/1.1 response parser (Content-Length or chunked; the body is JSON).
fn parse_http(buf: &[u8]) -> Result<(u16, Value)> {
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow!("bad HTTP response from kiri-sched"))?;
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let mut body = buf[split + 4..].to_vec();
    let code: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| anyhow!("bad status line: {head}"))?;
    if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        body = dechunk(&body);
    }
    let v = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).to_string()))
    };
    Ok((code, v))
}

fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(nl) = b.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size = usize::from_str_radix(
            String::from_utf8_lossy(&b[..nl])
                .split(';')
                .next()
                .unwrap_or("0")
                .trim(),
            16,
        )
        .unwrap_or(0);
        if size == 0 || b.len() < nl + 2 + size {
            break;
        }
        out.extend_from_slice(&b[nl + 2..nl + 2 + size]);
        b = &b[(nl + 4 + size).min(b.len())..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_chunked() {
        let r = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3\r\n:1}\r\n0\r\n\r\n";
        let (c, v) = parse_http(r).unwrap();
        assert_eq!(c, 200);
        assert_eq!(v, json!({"a":1}));
    }

    #[test]
    fn room_counts_foreign_holds() {
        let s = json!({
            "fault": null,
            "gpus": [{"card":0,"runtime":"vulkan-test","state":"ready"},{"card":1,"runtime":"inkling","state":"ready"}],
            "holds": [{"by":"admin-socket:ernie-bench","rt":"vulkan-test"},{"by":"admin-socket:hermes","rt":"inkling"}],
            "runtimes": [{"name":"vulkan-test","state":"ready","inflight":0},{"name":"inkling","state":"ready","inflight":1}]
        });
        let r = Sched::room(&s, &["inkling"], &["hermes"], &[]);
        assert_eq!(r.usable_cards, 1);
        assert_eq!(r.blockers.len(), 1);
        let s2 = json!({"gpus":[{"card":0,"runtime":null},{"card":1,"runtime":"maya-deepseek"}],
            "holds":[], "runtimes":[{"name":"maya-deepseek","state":"ready","inflight":0}]});
        assert_eq!(
            Sched::room(&s2, &[], &["hermes"], &["maya-deepseek"]).usable_cards,
            2
        );
        // idle and unheld: kiri-sched would hand its cards over, so it does not block
        assert_eq!(Sched::room(&s2, &[], &["hermes"], &[]).usable_cards, 2);
        let s3 = json!({"gpus":[{"card":0,"runtime":"comfyui-1a"},{"card":1,"runtime":null}],
            "holds":[], "runtimes":[{"name":"comfyui-1a","state":"ready","inflight":1}]});
        assert_eq!(Sched::room(&s3, &[], &["hermes"], &[]).usable_cards, 1);
    }
}
