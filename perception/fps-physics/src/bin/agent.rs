use fps_physics::protocol::{Session, MAX_LINE};
use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session = Session::default();
    let mut line = Vec::with_capacity(1024);
    let mut oversized = false;
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            break;
        }
        let n = buf
            .iter()
            .position(|&b| b == b'\n')
            .map_or(buf.len(), |i| i + 1);
        let complete = buf[n - 1] == b'\n';
        if !oversized && line.len() + n <= MAX_LINE {
            line.extend_from_slice(&buf[..n]);
        } else {
            oversized = true;
        }
        input.consume(n);
        if complete {
            respond(&mut out, &mut session, &line, oversized)?;
            line.clear();
            oversized = false;
        }
    }
    if !line.is_empty() || oversized {
        respond(&mut out, &mut session, &line, oversized)?;
    }
    Ok(())
}
fn respond(
    out: &mut impl Write,
    session: &mut Session,
    bytes: &[u8],
    oversized: bool,
) -> io::Result<()> {
    let result = if oversized {
        serde_json::json!({"version":3,"ok":false,"error":{"code":"invalid_argument","message":"request exceeds 1048576 bytes"}})
    } else {
        match std::str::from_utf8(bytes) {
            Ok(line) => session.handle(line),
            Err(_) => {
                serde_json::json!({"version":3,"ok":false,"error":{"code":"invalid_argument","message":"request must be UTF-8"}})
            }
        }
    };
    serde_json::to_writer(&mut *out, &result)?;
    writeln!(out)?;
    out.flush()
}
