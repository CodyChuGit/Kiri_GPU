//! Shared code for hermes-gate and box-mcp.
pub mod sched;

/// One JSON line on stderr (journald / `docker logs`).
pub fn log(event: &str, v: serde_json::Value) {
    let mut o = serde_json::json!({"at": chrono::Utc::now().to_rfc3339(), "event": event});
    if let (Some(m), serde_json::Value::Object(extra)) = (o.as_object_mut(), v) {
        m.extend(extra);
    }
    eprintln!("{o}");
}
