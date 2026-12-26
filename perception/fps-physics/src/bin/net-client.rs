use fps_physics::{engine::network::UdpClient, Action};
use std::time::{Duration, Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let server = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("127.0.0.1:47003")
        .parse()?;
    let ticks = args
        .get(2)
        .map(|v| v.parse::<u64>())
        .transpose()?
        .unwrap_or(600);
    let mut client = UdpClient::connect(server)?;
    let timeout = Instant::now() + Duration::from_secs(5);
    while !client.connected() {
        client.poll()?;
        if Instant::now() > timeout {
            return Err("server handshake timed out".into());
        }
        std::thread::sleep(Duration::from_millis(8));
    }
    let mut next = Instant::now();
    for _ in 0..ticks {
        client.poll()?;
        client.step(Action {
            movement: [0., 1.],
            ..Default::default()
        })?;
        next += Duration::from_secs_f64(1. / 120.);
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    client.poll()?;
    let prediction = client.predictor()?;
    println!(
        "{}",
        serde_json::json!({"actor":prediction.actor(),"tick":prediction.simulation().tick(),"authority_packets":client.authority_packets(),"state":prediction.simulation().actor(prediction.actor())?})
    );
    Ok(())
}
