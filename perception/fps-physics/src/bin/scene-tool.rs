use fps_physics::{
    engine::{
        assets::{import_gltf, CollisionMode, ImportOptions},
        map_builder::map_builder_guide,
        replay::{ReplayPlayer, ReplayTape},
    },
    MapBlueprint, Scene, Simulation,
};
use std::path::Path;
fn load(path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if std::fs::metadata(path)?.len() > 32 * 1024 * 1024 {
        return Err("file exceeds 32 MiB".into());
    }
    Ok(std::fs::read(path)?)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("help");
    match command{
        "import"=>{let input=args.get(2).ok_or("missing asset path")?;let output=args.get(3).ok_or("missing output scene path")?;let mut options=ImportOptions::default();
            match args.get(4).map(String::as_str){Some("convex")=>{options.mode=CollisionMode::Convex;options.dynamic=true;},Some("decompose")=>{options.mode=CollisionMode::Decompose;options.dynamic=true;},None|Some("mesh")=>{},_=>return Err("mode must be mesh, convex or decompose".into())}
            let scene=import_gltf(Path::new(input),&options)?;let bytes=serde_json::to_vec_pretty(&scene)?;if bytes.len()>32*1024*1024{return Err("cooked scene exceeds the 32 MiB file budget; split the level".into());}std::fs::write(output,bytes)?;println!("Imported {} physical objects into {output}",scene.entities.len());
        },
        "validate"=>{let scene:Scene=serde_json::from_slice(&load(args.get(2).ok_or("missing scene path")?)?)?;let sim=Simulation::new(scene)?;println!("{}",serde_json::to_string_pretty(&sim.stats())?);},
        "build-map"=>{
            let blueprint:MapBlueprint=serde_json::from_slice(&load(args.get(2).ok_or("missing blueprint path")?)?)?;
            let (scene,summary)=blueprint.compile()?;
            let _=Simulation::new(scene.clone())?;
            let bytes=serde_json::to_vec_pretty(&scene)?;
            if bytes.len()>32*1024*1024{return Err("compiled scene exceeds 32 MiB budget".into());}
            if let Some(output)=args.get(3){
                std::fs::write(output,bytes)?;
                println!("{}",serde_json::to_string_pretty(&summary)?);
            }else{
                println!("{}",String::from_utf8(bytes)?);
            }
        },
        "map-guide"=>{println!("{}",serde_json::to_string_pretty(&map_builder_guide())?);},
        "replay"=>{let tape:ReplayTape=serde_json::from_slice(&load(args.get(2).ok_or("missing replay path")?)?)?;let mut player=ReplayPlayer::new(tape)?;let cursor=args.get(3).map(|s|s.parse::<usize>()).transpose()?.unwrap_or(player.len());player.seek(cursor)?;
            let result=serde_json::json!({"cursor":cursor,"tick":player.simulation().tick(),"hash":player.simulation().state_hash()?,"observation":player.simulation().observe(),"debug":player.simulation().debug_frame(5000)});
            if let Some(output)=args.get(4){std::fs::write(output,serde_json::to_vec_pretty(&result)?)?;}else{println!("{}",serde_json::to_string_pretty(&result)?);}
        },
        _=>println!("scene-tool import asset.gltf|asset.glb scene.json [mesh|convex|decompose]\nscene-tool validate scene.json\nscene-tool build-map blueprint.json [scene.json]\nscene-tool map-guide\nscene-tool replay recording.json [command_cursor] [report.json]"),
    }
    Ok(())
}
