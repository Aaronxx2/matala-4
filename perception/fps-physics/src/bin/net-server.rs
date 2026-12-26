use fps_physics::engine::network::UdpServer;
use std::time::{Duration, Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let address = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("127.0.0.1:47003")
        .parse()?;
    let ticks = args
        .get(2)
        .map(|v| v.parse::<u64>())
        .transpose()?
        .unwrap_or(u64::MAX);
    let mut server = UdpServer::bind(address)?;
    println!("UDP {} | 120 Hz | 4 player slots", server.local_addr()?);
    let mut next = Instant::now();
    for _ in 0..ticks {
        server.tick()?;
        next += Duration::from_secs_f64(1. / 120.);
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    println!("{}", serde_json::to_string(&server.simulation().stats())?);
    Ok(())
}
