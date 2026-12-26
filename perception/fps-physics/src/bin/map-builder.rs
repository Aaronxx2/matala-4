//! Local HTTP backend for the graphical Map Builder studio.
//! Pure Rust std + fps-physics (no external web frameworks), validating and compiling
//! every map with the exact Simulation engine and launching `playground` on demand.
use fps_physics::{
    engine::map_builder::{map_builder_guide, MapGround, MapMode, MaterialPreset},
    MapBlueprint, Simulation, TextureKind,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::Command,
};

const UI_HTML: &str = include_str!("../map_builder_ui.html");
const MAX_BODY: usize = 8 * 1024 * 1024;

#[derive(Deserialize)]
struct SaveRequest {
    blueprint: MapBlueprint,
}

#[derive(Deserialize)]
struct LaunchRequest {
    blueprint: MapBlueprint,
    #[serde(default)]
    driving: bool,
}

fn sanitize_name(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else if c.is_whitespace() {
                '-'
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    let trimmed = cleaned.trim_matches(|c| c == '-' || c == '_');
    if trimmed.is_empty() {
        "custom-map".to_string()
    } else {
        trimmed.to_string()
    }
}

fn maps_dir() -> PathBuf {
    if Path::new("maps").is_dir() || Path::new("Cargo.toml").is_file() || Path::new("bin").is_dir()
    {
        return PathBuf::from("maps");
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.file_name().is_some_and(|n| n == "bin") {
                if let Some(root) = dir.parent() {
                    return root.join("maps");
                }
            }
            return dir.join("maps");
        }
    }
    PathBuf::from("maps")
}

fn save_blueprint_and_scene(
    blueprint: &MapBlueprint,
) -> Result<
    (
        String,
        PathBuf,
        PathBuf,
        fps_physics::MapCompileSummary,
        Value,
    ),
    String,
> {
    let (scene, summary) = blueprint.compile().map_err(|e| e.to_string())?;
    let sim = Simulation::new(scene.clone()).map_err(|e| e.to_string())?;
    let stats = json!(sim.stats());
    let name = sanitize_name(&blueprint.name);
    let dir = maps_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let bp_path = dir.join(format!("{name}.blueprint.json"));
    let sc_path = dir.join(format!("{name}.scene.json"));
    let bp_bytes = serde_json::to_vec_pretty(blueprint).map_err(|e| e.to_string())?;
    let sc_bytes = serde_json::to_vec_pretty(&scene).map_err(|e| e.to_string())?;
    std::fs::write(&bp_path, bp_bytes).map_err(|e| e.to_string())?;
    std::fs::write(&sc_path, sc_bytes).map_err(|e| e.to_string())?;
    Ok((name, bp_path, sc_path, summary, stats))
}

fn find_playground_binary() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "playground.exe"
    } else {
        "playground"
    };
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let sibling = dir.join(exe_name);
            if sibling.is_file() {
                return Some(sibling);
            }
            if let Some(root) = dir.parent() {
                let in_bin = root.join("bin").join(exe_name);
                if in_bin.is_file() {
                    return Some(in_bin);
                }
            }
        }
    }
    [
        PathBuf::from("bin").join(exe_name),
        PathBuf::from("target/release").join(exe_name),
        PathBuf::from("target/debug").join(exe_name),
    ]
    .into_iter()
    .find(|cand| cand.is_file())
}

fn launch_playground(scene_path: &Path, driving: bool) -> Result<String, String> {
    if let Some(bin) = find_playground_binary() {
        let mut cmd = Command::new(&bin);
        cmd.arg("--scene").arg(scene_path);
        if driving {
            cmd.arg("--driving");
        }
        cmd.spawn()
            .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
        return Ok(format!("Launched {}", bin.display()));
    }
    let mut cmd = Command::new("cargo");
    cmd.args([
        "run",
        "--release",
        "--locked",
        "--features",
        "viewer",
        "--bin",
        "playground",
        "--",
        "--scene",
    ]);
    cmd.arg(scene_path);
    if driving {
        cmd.arg("--driving");
    }
    cmd.spawn()
        .map_err(|e| format!("failed to launch cargo playground: {e}"))?;
    Ok("Launched via cargo run".into())
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("empty request".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 64 * 1024 {
            return Err("headers too large".into());
        }
    };
    let head = std::str::from_utf8(&buf[..header_end]).map_err(|e| e.to_string())?;
    let mut lines = head.lines();
    let req_line = lines.next().ok_or("missing request line")?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().ok_or("missing method")?.to_string();
    let path = parts.next().ok_or("missing path")?.to_string();

    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_len > MAX_BODY {
        return Err("request body exceeds 8 MiB".into());
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok((method, path, body))
}

fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_json(stream: &mut TcpStream, status: &str, value: &Value) {
    let bytes = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    write_response(stream, status, "application/json; charset=utf-8", &bytes);
}

fn empty_blueprint(mode: MapMode) -> MapBlueprint {
    MapBlueprint {
        name: match mode {
            MapMode::Driving => "ma-piste".into(),
            MapMode::Fps => "ma-map-fps".into(),
        },
        mode,
        gravity: None,
        spawn: [0.0, 0.02, -8.0],
        ground: MapGround {
            size: [200.0, 200.0],
            material: Some(match mode {
                MapMode::Driving => MaterialPreset::Asphalt,
                MapMode::Fps => MaterialPreset::Concrete,
            }),
            ..Default::default()
        },
        elements: Vec::new(),
    }
}

fn handle_client(mut stream: TcpStream) {
    let Ok((method, raw_path, body)) = read_http_request(&mut stream) else {
        return;
    };
    let path = raw_path.split('?').next().unwrap_or("/");
    match (method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                UI_HTML.as_bytes(),
            );
        }
        ("GET", "/api/info") => {
            write_json(
                &mut stream,
                "200 OK",
                &json!({
                    "textures": TextureKind::ALL_NAMES,
                    "materials": MaterialPreset::ALL_NAMES,
                    "guide": map_builder_guide(),
                    "presets": {
                        "circuit": MapBlueprint::starter_circuit(),
                        "stunt_park": MapBlueprint::starter_stunt_park(),
                        "empty_driving": empty_blueprint(MapMode::Driving),
                        "empty_fps": empty_blueprint(MapMode::Fps),
                    }
                }),
            );
        }
        ("GET", "/api/maps") => {
            let dir = maps_dir();
            let mut names = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    if let Some(fname) = entry.file_name().to_str() {
                        if let Some(stem) = fname.strip_suffix(".blueprint.json") {
                            names.push(stem.to_string());
                        }
                    }
                }
            }
            names.sort();
            write_json(&mut stream, "200 OK", &json!({ "maps": names }));
        }
        ("GET", p) if p.starts_with("/api/maps/") => {
            let raw_name = &p["/api/maps/".len()..];
            let safe = sanitize_name(raw_name);
            let file = maps_dir().join(format!("{safe}.blueprint.json"));
            match std::fs::read(&file)
                .map_err(|e| e.to_string())
                .and_then(|b| serde_json::from_slice::<MapBlueprint>(&b).map_err(|e| e.to_string()))
            {
                Ok(bp) => write_json(
                    &mut stream,
                    "200 OK",
                    &json!({ "ok": true, "blueprint": bp }),
                ),
                Err(e) => write_json(
                    &mut stream,
                    "404 Not Found",
                    &json!({ "ok": false, "error": e }),
                ),
            }
        }
        ("POST", "/api/compile") => {
            let res: Result<Value, String> = serde_json::from_slice::<SaveRequest>(&body)
                .map_err(|e| e.to_string())
                .and_then(|req| {
                    let (scene, summary) = req.blueprint.compile().map_err(|e| e.to_string())?;
                    let sim = Simulation::new(scene.clone()).map_err(|e| e.to_string())?;
                    Ok(json!({
                        "ok": true,
                        "summary": summary,
                        "stats": sim.stats(),
                        "scene": scene,
                    }))
                });
            match res {
                Ok(val) => write_json(&mut stream, "200 OK", &val),
                Err(e) => write_json(&mut stream, "200 OK", &json!({ "ok": false, "error": e })),
            }
        }
        ("POST", "/api/save") => {
            let res: Result<Value, String> = serde_json::from_slice::<SaveRequest>(&body)
                .map_err(|e| e.to_string())
                .and_then(|req| {
                    let (name, bp_path, sc_path, summary, stats) =
                        save_blueprint_and_scene(&req.blueprint)?;
                    Ok(json!({
                        "ok": true,
                        "name": name,
                        "blueprint_path": bp_path.to_string_lossy(),
                        "scene_path": sc_path.to_string_lossy(),
                        "summary": summary,
                        "stats": stats,
                    }))
                });
            match res {
                Ok(val) => write_json(&mut stream, "200 OK", &val),
                Err(e) => write_json(&mut stream, "200 OK", &json!({ "ok": false, "error": e })),
            }
        }
        ("POST", "/api/launch") => {
            let res: Result<Value, String> = serde_json::from_slice::<LaunchRequest>(&body)
                .map_err(|e| e.to_string())
                .and_then(|req| {
                    let (name, bp_path, sc_path, summary, stats) =
                        save_blueprint_and_scene(&req.blueprint)?;
                    let use_driving = req.driving && summary.vehicles > 0;
                    let msg = launch_playground(&sc_path, use_driving)?;
                    Ok(json!({
                        "ok": true,
                        "name": name,
                        "message": msg,
                        "blueprint_path": bp_path.to_string_lossy(),
                        "scene_path": sc_path.to_string_lossy(),
                        "summary": summary,
                        "stats": stats,
                    }))
                });
            match res {
                Ok(val) => write_json(&mut stream, "200 OK", &val),
                Err(e) => write_json(&mut stream, "200 OK", &json!({ "ok": false, "error": e })),
            }
        }
        _ => {
            write_json(
                &mut stream,
                "404 Not Found",
                &json!({ "ok": false, "error": "not found" }),
            );
        }
    }
}

fn open_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut port: u16 = 47080;
    let mut no_open = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => port = args.next().ok_or("missing port")?.parse()?,
            "--no-open" => no_open = true,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }

    // Seed starter blueprints if `maps/` has none yet.
    let dir = maps_dir();
    if std::fs::create_dir_all(&dir).is_ok() {
        for bp in [
            MapBlueprint::starter_circuit(),
            MapBlueprint::starter_stunt_park(),
        ] {
            let p = dir.join(format!("{}.blueprint.json", sanitize_name(&bp.name)));
            if !p.exists() {
                if let Ok(bytes) = serde_json::to_vec_pretty(&bp) {
                    let _ = std::fs::write(p, bytes);
                }
            }
        }
    }

    let listener =
        TcpListener::bind(("127.0.0.1", port)).or_else(|_| TcpListener::bind(("127.0.0.1", 0)))?;
    let actual_port = listener.local_addr()?.port();
    let url = format!("http://127.0.0.1:{actual_port}/");
    println!("FPS Physics Map Builder ready at {url}");
    println!("Press Ctrl+C to stop.");
    if !no_open {
        open_browser(&url);
    }

    for stream in listener.incoming().flatten() {
        handle_client(stream);
    }
    Ok(())
}
