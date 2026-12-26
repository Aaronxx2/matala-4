//! Offline, bounded glTF/GLB collision import. No texture or network loading.
use super::{invalid, EntitySpec, Motion, Result, Scene, ShapeSpec};
use crate::Vec3;
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
const MAX_ASSET_BYTES: u64 = 32 * 1024 * 1024;
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionMode {
    #[default]
    Mesh,
    Convex,
    Decompose,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhysicalMaterial {
    pub friction: f32,
    pub restitution: f32,
    pub density: f32,
}
impl Default for PhysicalMaterial {
    fn default() -> Self {
        Self {
            friction: 0.7,
            restitution: 0.,
            density: 200.,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImportOptions {
    pub first_id: u32,
    pub scale: f32,
    pub mode: CollisionMode,
    pub dynamic: bool,
    pub materials: BTreeMap<String, PhysicalMaterial>,
    pub max_hulls: u32,
    pub resolution: u32,
}
impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            first_id: 1000,
            scale: 1.,
            mode: CollisionMode::Mesh,
            dynamic: false,
            materials: BTreeMap::new(),
            max_hulls: 16,
            resolution: 32,
        }
    }
}
pub fn import_gltf(path: &Path, options: &ImportOptions) -> Result<Scene> {
    if options.first_id == 0
        || !options.scale.is_finite()
        || !(0.001..=1000.).contains(&options.scale)
        || !(1..=64).contains(&options.max_hulls)
        || !(8..=128).contains(&options.resolution)
    {
        return Err(invalid("invalid import options"));
    }
    if options.dynamic && matches!(options.mode, CollisionMode::Mesh) {
        return Err(invalid("dynamic imports require convex or decompose mode"));
    }
    let bytes = read_bounded(path)?;
    let gltf = gltf::Gltf::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
    let base = path
        .parent()
        .unwrap_or(Path::new("."))
        .canonicalize()
        .map_err(|e| invalid(e.to_string()))?;
    let mut buffers = Vec::new();
    let mut bytes_total = bytes.len() as u64;
    for buffer in gltf.buffers() {
        let data = match buffer.source() {
            gltf::buffer::Source::Bin => gltf
                .blob
                .clone()
                .ok_or_else(|| invalid("missing GLB binary chunk"))?,
            gltf::buffer::Source::Uri(uri) => {
                if let Some((header, payload)) = uri
                    .split_once(',')
                    .filter(|(h, _)| h.starts_with("data:") && h.ends_with(";base64"))
                {
                    let _ = header;
                    base64::engine::general_purpose::STANDARD
                        .decode(payload)
                        .map_err(|e| invalid(e.to_string()))?
                } else {
                    let resolved = resolve_buffer(&base, uri)?;
                    read_bounded(&resolved)?
                }
            }
        };
        bytes_total += data.len() as u64;
        if bytes_total > MAX_ASSET_BYTES {
            return Err(invalid("asset buffer budget exceeds 32 MiB"));
        }
        if data.len() < buffer.length() {
            return Err(invalid("buffer shorter than declared"));
        }
        buffers.push(data);
    }
    let mut scene = Scene {
        spawn: [0., 2., -3.],
        ..Default::default()
    };
    let nodes = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .ok_or_else(|| invalid("asset has no scene"))?
        .nodes();
    let root = glam::Mat4::from_scale(Vec3::splat(options.scale));
    let mut budget = (0usize, 0usize, 0usize);
    for node in nodes {
        visit(node, root, 0, &buffers, options, &mut scene, &mut budget)?;
    }
    if scene.entities.is_empty() {
        return Err(invalid("no triangle primitives found"));
    }
    scene.validate()?;
    Ok(scene)
}
fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path).map_err(|e| invalid(e.to_string()))?;
    if meta.len() > MAX_ASSET_BYTES {
        return Err(invalid("asset file exceeds 32 MiB"));
    }
    std::fs::read(path).map_err(|e| invalid(e.to_string()))
}
fn resolve_buffer(base: &Path, uri: &str) -> Result<PathBuf> {
    if uri.contains(':') || uri.contains('%') || uri.contains('?') || uri.contains('#') {
        return Err(invalid(
            "only plain relative buffer paths or base64 data URIs are supported",
        ));
    }
    let path = base
        .join(uri)
        .canonicalize()
        .map_err(|e| invalid(e.to_string()))?;
    if !path.starts_with(base) {
        return Err(invalid("buffer path escapes the asset directory"));
    }
    Ok(path)
}
fn visit(
    node: gltf::Node<'_>,
    parent: glam::Mat4,
    depth: usize,
    buffers: &[Vec<u8>],
    options: &ImportOptions,
    scene: &mut Scene,
    budget: &mut (usize, usize, usize),
) -> Result<()> {
    budget.2 += 1;
    if budget.2 > 16_384 {
        return Err(invalid("expanded node budget exceeded"));
    }
    if depth > 64 || scene.entities.len() >= super::MAX_ENTITIES {
        return Err(invalid("node hierarchy or entity budget exceeded"));
    }
    let world = parent * glam::Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            if scene.entities.len() >= super::MAX_ENTITIES {
                return Err(invalid("entity budget exceeded"));
            }
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                return Err(invalid("only triangle-list glTF primitives are supported"));
            }
            let positions = primitive
                .get(&gltf::Semantic::Positions)
                .ok_or_else(|| invalid("primitive lacks POSITION"))?;
            if positions.count() > super::MAX_TRIANGLES * 3 {
                return Err(invalid("primitive vertex budget exceeded"));
            }
            budget.0 += positions.count();
            if budget.0 > super::MAX_TRIANGLES * 3 {
                return Err(invalid("expanded vertex budget exceeded"));
            }
            if primitive
                .indices()
                .is_some_and(|a| a.count() > super::MAX_TRIANGLES * 3)
            {
                return Err(invalid("index budget exceeded"));
            }
            let reader = primitive.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
            let mut vertices: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| invalid("invalid position accessor"))?
                .map(|p| world.transform_point3(Vec3::from_array(p)).to_array())
                .collect();
            let indices: Vec<u32> = if let Some(indices) = reader.read_indices() {
                indices.into_u32().collect()
            } else {
                (0..vertices.len() as u32).collect()
            };
            if !indices.len().is_multiple_of(3) || indices.len() / 3 > super::MAX_TRIANGLES {
                return Err(invalid("invalid triangle index count"));
            }
            let mut triangles: Vec<[u32; 3]> = indices.as_chunks::<3>().0.to_vec();
            budget.1 += triangles.len();
            if budget.1 > super::MAX_TRIANGLES {
                return Err(invalid("expanded triangle budget exceeded"));
            }
            for &v in &vertices {
                super::scene::bounded_vec(v, 10_000., "imported position")?;
            }
            let low = vertices
                .iter()
                .map(|&v| Vec3::from_array(v))
                .reduce(Vec3::min)
                .ok_or_else(|| invalid("empty primitive"))?;
            let high = vertices
                .iter()
                .map(|&v| Vec3::from_array(v))
                .reduce(Vec3::max)
                .expect("nonempty");
            let center = (low + high) * 0.5;
            for v in &mut vertices {
                *v = (Vec3::from_array(*v) - center).to_array();
            }
            ShapeSpec::Mesh {
                vertices: vertices.clone(),
                triangles: triangles.clone(),
            }
            .validate()?;
            // glTF often duplicates positions at UV/normal seams. Collision cooking
            // welds those positions so internal edges and closed-volume tests agree.
            let mut unique = BTreeMap::new();
            let mut welded = Vec::new();
            let mut remap = Vec::with_capacity(vertices.len());
            for &v in &vertices {
                let key = v.map(|x| if x == 0. { 0 } else { x.to_bits() });
                let index = *unique.entry(key).or_insert_with(|| {
                    let i = welded.len() as u32;
                    welded.push(v);
                    i
                });
                remap.push(index);
            }
            for triangle in &mut triangles {
                for i in triangle {
                    *i = remap[*i as usize];
                }
            }
            vertices = welded;
            let shape = match options.mode {
                CollisionMode::Mesh => ShapeSpec::Mesh {
                    vertices,
                    triangles,
                },
                CollisionMode::Convex => ShapeSpec::Convex {
                    vertices: convex_vertices(&vertices)?,
                },
                CollisionMode::Decompose => decompose(&vertices, &triangles, options)?,
            };
            let id = options
                .first_id
                .checked_add(scene.entities.len() as u32)
                .ok_or_else(|| invalid("import ID overflow"))?;
            let mut e = EntitySpec {
                shape,
                ..EntitySpec::cuboid(id, center.to_array(), [1.; 3])
            };
            if options.dynamic {
                e.motion = Motion::Dynamic;
            }
            e.color = primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_factor()[..3]
                .try_into()
                .expect("RGB");
            if let Some(material) = primitive
                .material()
                .name()
                .and_then(|name| options.materials.get(name))
            {
                e.friction = material.friction;
                e.restitution = material.restitution;
                e.density = material.density;
            }
            e.validate()?;
            scene.entities.push(e);
        }
    }
    for child in node.children() {
        visit(child, world, depth + 1, buffers, options, scene, budget)?;
    }
    Ok(())
}
fn convex_vertices(vertices: &[[f32; 3]]) -> Result<Vec<[f32; 3]>> {
    let points: Vec<_> = vertices
        .iter()
        .map(|&v| super::rp::Vector::from_array(v))
        .collect();
    let shape = super::rp::SharedShape::convex_hull(&points)
        .ok_or_else(|| invalid("hull has no volume"))?;
    let vertices: Vec<[f32; 3]> = shape
        .as_convex_polyhedron()
        .expect("convex")
        .points()
        .iter()
        .map(|v| v.to_array())
        .collect();
    ShapeSpec::Convex {
        vertices: vertices.clone(),
    }
    .validate()?;
    Ok(vertices)
}
fn decompose(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    options: &ImportOptions,
) -> Result<ShapeSpec> {
    let mut edges = BTreeMap::<(u32, u32), (u32, i32)>::new();
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let e = edges.entry((a.min(b), a.max(b))).or_default();
            e.0 += 1;
            e.1 += if a < b { 1 } else { -1 };
        }
    }
    if edges
        .values()
        .any(|&(count, winding)| count != 2 || winding != 0)
    {
        return Err(invalid(
            "decomposition requires a closed consistently oriented mesh",
        ));
    }
    convex_vertices(vertices)?;
    let points: Vec<_> = vertices
        .iter()
        .map(|&v| super::rp::Vector::from_array(v))
        .collect();
    let params = rapier3d::parry::transformation::vhacd::VHACDParameters {
        resolution: options.resolution,
        max_convex_hulls: options.max_hulls,
        ..Default::default()
    };
    let shape =
        super::rp::SharedShape::convex_decomposition_with_params(&points, triangles, &params);
    let compound = shape
        .as_compound()
        .ok_or_else(|| invalid("decomposition failed"))?;
    let parts: Vec<Vec<[f32; 3]>> = compound
        .shapes()
        .iter()
        .map(|(pose, part)| {
            part.as_convex_polyhedron()
                .expect("VHACD convex part")
                .points()
                .iter()
                .map(|p| (*pose * *p).to_array())
                .collect()
        })
        .collect();
    let shape = ShapeSpec::Compound { parts };
    shape.validate()?;
    Ok(shape)
}
