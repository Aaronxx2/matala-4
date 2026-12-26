struct Camera {
    vp: mat4x4<f32>,
    eye: vec4<f32>,
    hud: vec4<f32>,
    hud2: vec4<f32>,
    hud3: vec4<f32>,
}
struct Instance {
    // deform.x = capsule height stretch, deform.y = texture_id, deform.z = texture_scale
    deform: vec4<f32>,
    model: mat4x4<f32>,
    color: vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
struct Varying {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) mat: vec4<f32>,
}
@vertex fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @builtin(instance_index) i: u32) -> Varying {
    let instance = instances[i];
    var local = p;
    local.y += sign(p.y) * instance.deform.x;
    let world = instance.model * vec4(local, 1.0);
    var out: Varying;
    out.clip = camera.vp * world;
    out.world = world.xyz;
    out.normal = normalize((instance.model * vec4(n, 0.0)).xyz);
    out.color = instance.color;
    out.mat = vec4(instance.deform.y, max(instance.deform.z, 0.05), 0.0, 0.0);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2(1.0, 0.0));
    let c = hash21(i + vec2(0.0, 1.0));
    let d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment fn fs(v: Varying) -> @location(0) vec4<f32> {
    if (v.color.a < 0.05) {
        discard;
    }
    let normal = normalize(v.normal);
    let an = abs(normal);
    let raw_uv = select(
        select(v.world.xy, v.world.zy, an.x > an.z),
        v.world.xz,
        an.y >= an.x && an.y >= an.z
    );
    let scale = v.mat.y;
    let uv = raw_uv * scale;
    let tex_id = i32(round(v.mat.x));
    let dist = distance(v.world, camera.eye.xyz);
    let detail_fade = 1.0 / (1.0 + dist * 0.014);

    var albedo = v.color.xyz;
    var spec_strength = 0.20;
    var spec_power = 32.0;

    if (tex_id == 0) {
        // Grid
        let d_grid = abs(fract(uv - 0.5) - 0.5);
        let aa = max(fwidth(uv), vec2(0.0002));
        let line = 1.0 - min(
            smoothstep(vec2(0.0), aa * 1.3, d_grid).x,
            smoothstep(vec2(0.0), aa * 1.3, d_grid).y
        );
        albedo = albedo * mix(1.0, 0.76, line * detail_fade);
    } else if (tex_id == 1) {
        // Solid smooth paint (cars, actors)
        spec_strength = 0.42;
        spec_power = 48.0;
    } else if (tex_id == 2) {
        // Asphalt
        let grain = value_noise(uv * 9.0) * 0.65 + value_noise(uv * 27.0) * 0.35;
        let blotch = value_noise(uv * 0.45);
        albedo = albedo * mix(0.84, 1.16, grain * detail_fade + 0.5 * (1.0 - detail_fade)) * mix(0.92, 1.08, blotch);
        spec_strength = 0.09;
        spec_power = 18.0;
    } else if (tex_id == 3) {
        // Checkerboard
        let cell = floor(uv * 2.0);
        let odd = abs((cell.x + cell.y) - 2.0 * floor((cell.x + cell.y) * 0.5));
        albedo = mix(albedo * 0.42, min(albedo * 1.25 + vec3(0.18), vec3(1.0)), odd);
        spec_strength = 0.24;
    } else if (tex_id == 4) {
        // Brick masonry
        let buv = vec2(uv.x * 1.6, uv.y * 3.2);
        let row = floor(buv.y);
        let shifted_x = buv.x + select(0.0, 0.5, abs(row - 2.0 * floor(row * 0.5)) > 0.5);
        let cell = vec2(floor(shifted_x), row);
        let f = fract(vec2(shifted_x, buv.y));
        let mortar = step(0.07, f.x) * step(0.11, f.y);
        let vary = 0.85 + 0.28 * hash21(cell);
        albedo = mix(vec3(0.62, 0.60, 0.56), albedo * vary, mix(1.0, mortar, detail_fade));
        spec_strength = 0.08;
    } else if (tex_id == 5) {
        // Wood planks & grain
        let plank_row = floor(uv.y * 3.0);
        let plank_f = fract(uv.y * 3.0);
        let seam = smoothstep(0.0, 0.06, plank_f) * smoothstep(1.0, 0.94, plank_f);
        let grain = sin(uv.x * 7.0 + value_noise(vec2(uv.x * 1.5, uv.y * 9.0)) * 5.0) * 0.5 + 0.5;
        let plank_tint = 0.88 + 0.22 * hash21(vec2(plank_row, floor(uv.x * 0.4)));
        albedo = albedo * plank_tint * mix(0.84, 1.12, grain) * mix(0.55, 1.0, mix(1.0, seam, detail_fade));
        spec_strength = 0.14;
    } else if (tex_id == 6) {
        // Concrete slabs
        let f = fract(uv * 0.5);
        let joint = step(0.025, f.x) * step(0.025, f.y);
        let mottle = value_noise(uv * 2.4) * 0.6 + value_noise(uv * 11.0) * 0.4;
        albedo = albedo * mix(0.86, 1.12, mottle) * mix(0.74, 1.0, mix(1.0, joint, detail_fade));
        spec_strength = 0.10;
    } else if (tex_id == 7) {
        // Brushed / diamond-plate metal
        let brush = value_noise(vec2(uv.x * 24.0, uv.y * 2.5));
        let dia = abs(fract(uv.x * 4.0 + uv.y * 4.0) - 0.5) + abs(fract(uv.x * 4.0 - uv.y * 4.0) - 0.5);
        let ridge = smoothstep(0.32, 0.16, dia);
        albedo = albedo * mix(0.85, 1.18, brush) + vec3(0.09) * ridge * detail_fade;
        spec_strength = 0.52;
        spec_power = 44.0;
    } else if (tex_id == 8) {
        // Grass turf
        let n1 = value_noise(uv * 0.6);
        let n2 = value_noise(uv * 4.5);
        let n3 = value_noise(uv * 18.0);
        albedo = albedo * mix(0.75, 1.22, n1 * 0.45 + n2 * 0.35 + n3 * 0.20);
        spec_strength = 0.04;
    } else if (tex_id == 9) {
        // Gravel / rally dirt
        let pebble = value_noise(uv * 14.0);
        let fine = value_noise(uv * 36.0);
        let macro_n = value_noise(uv * 0.7);
        albedo = albedo * mix(0.74, 1.24, pebble * 0.5 + fine * 0.3 + macro_n * 0.2);
        spec_strength = 0.06;
    } else if (tex_id == 10) {
        // Ice
        let streak = value_noise(vec2(uv.x * 3.0 + uv.y * 1.2, uv.y * 0.8));
        let glint = smoothstep(0.68, 0.95, value_noise(uv * 8.0));
        albedo = mix(albedo * 0.92, vec3(0.92, 0.98, 1.0), streak * 0.28 + glint * 0.25);
        spec_strength = 0.62;
        spec_power = 64.0;
    } else if (tex_id == 11) {
        // Water ripples
        let w1 = sin(uv.x * 3.4 + uv.y * 2.1 + value_noise(uv * 1.8) * 3.0);
        let w2 = cos(uv.x * 2.2 - uv.y * 3.8);
        let crest = (w1 + w2) * 0.25 + 0.5;
        albedo = mix(albedo * 0.78, min(albedo * 1.3 + vec3(0.16, 0.22, 0.26), vec3(1.0)), crest);
        spec_strength = 0.58;
        spec_power = 56.0;
    } else if (tex_id == 12) {
        // Hazard diagonal stripes
        let stripe = step(0.5, fract((uv.x + uv.y) * 1.35));
        albedo = mix(vec3(0.10, 0.11, 0.13), albedo, stripe);
        spec_strength = 0.22;
    } else if (tex_id == 13) {
        // Racing curb stripes
        let stripe = step(0.5, fract((uv.x + uv.y) * 0.65));
        albedo = mix(vec3(0.94, 0.94, 0.96), albedo, stripe);
        spec_strength = 0.16;
    }

    let sun_dir = normalize(vec3(-0.42, 0.84, -0.34));
    let view_dir = normalize(camera.eye.xyz - v.world);
    let half_v = normalize(sun_dir + view_dir);
    let hemi = mix(vec3(0.22, 0.24, 0.28), vec3(0.46, 0.54, 0.64), normal.y * 0.5 + 0.5);
    let diff = max(dot(normal, sun_dir), 0.0) * 0.72;
    let spec = pow(max(dot(normal, half_v), 0.0), spec_power) * spec_strength;
    let base = albedo * (hemi + vec3(diff)) + vec3(spec);
    let fog = 1.0 - exp(-dist * 0.0042);
    return vec4(mix(base, vec3(0.04, 0.065, 0.105), fog), v.color.a);
}
@vertex fn vs_hud(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(p[i], 0.0, 1.0);
}
@fragment fn fs_hud(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let w = camera.hud.x;
    let h = camera.hud.y;
    if (camera.hud3.w > 0.5) {
        // Driving telemetry HUD (bottom-left: speed + pedals, bottom-right: RPM + gears + slip)
        if (p.x >= 24.0 && p.x <= 204.0 && p.y >= h - 34.0 && p.y <= h - 22.0) {
            let fill = clamp(camera.hud.z / 65.0, 0.0, 1.0) * 180.0;
            let bar_col = select(vec3(0.14, 0.2, 0.26), vec3(0.25, 0.85, 1.0), p.x - 24.0 < fill);
            return vec4(bar_col, 0.92);
        }
        if (p.x >= 24.0 && p.x <= 144.0 && p.y >= h - 48.0 && p.y <= h - 40.0) {
            let fill = clamp(camera.hud2.z, 0.0, 1.0) * 120.0;
            return vec4(select(vec3(0.14, 0.2, 0.16), vec3(0.22, 0.92, 0.44), p.x - 24.0 < fill), 0.92);
        }
        if (p.x >= 24.0 && p.x <= 144.0 && p.y >= h - 60.0 && p.y <= h - 52.0) {
            let fill = clamp(camera.hud2.w, 0.0, 1.0) * 120.0;
            return vec4(select(vec3(0.22, 0.14, 0.14), vec3(0.96, 0.24, 0.20), p.x - 24.0 < fill), 0.92);
        }
        // Handbrake pip
        if (p.x >= 154.0 && p.x <= 176.0 && p.y >= h - 60.0 && p.y <= h - 40.0) {
            let c = select(vec3(0.18, 0.18, 0.2), vec3(1.0, 0.62, 0.12), camera.hud3.x > 0.5);
            return vec4(c, 0.92);
        }
        // ABS active pip
        if (p.x >= 182.0 && p.x <= 204.0 && p.y >= h - 60.0 && p.y <= h - 40.0) {
            let c = select(vec3(0.18, 0.18, 0.2), vec3(1.0, 0.92, 0.18), camera.hud3.y > 0.5);
            return vec4(c, 0.92);
        }
        // RPM tachometer bar (bottom-right)
        let rx0 = w - 224.0;
        let rx1 = w - 24.0;
        if (p.x >= rx0 && p.x <= rx1 && p.y >= h - 36.0 && p.y <= h - 22.0) {
            let frac = (p.x - rx0) / 200.0;
            let rpm_n = clamp(camera.hud2.x, 0.0, 1.0);
            let lit = frac < rpm_n;
            let hi = select(vec3(0.22, 0.88, 0.45), vec3(0.98, 0.72, 0.14), frac > 0.65);
            let hi2 = select(hi, vec3(0.98, 0.2, 0.16), frac > 0.85);
            return vec4(select(vec3(0.14, 0.16, 0.2), hi2, lit), 0.92);
        }
        // Gear pips (R + 1..6)
        if (p.x >= rx0 && p.x <= rx1 && p.y >= h - 56.0 && p.y <= h - 44.0) {
            let local_x = p.x - rx0;
            let slot = floor(local_x / 28.0);
            let in_pip = (local_x - slot * 28.0) < 22.0;
            if (in_pip && slot < 7.0) {
                let g = camera.hud2.y;
                if (slot < 0.5) {
                    let c = select(vec3(0.22, 0.14, 0.14), vec3(0.98, 0.22, 0.18), g < -0.5);
                    return vec4(c, 0.92);
                }
                let lit = g >= slot - 0.1;
                let c = select(vec3(0.14, 0.18, 0.22), vec3(0.28, 0.88, 1.0), lit);
                return vec4(c, 0.92);
            }
        }
        // Tire slip / drift bar
        if (p.x >= rx0 && p.x <= rx1 && p.y >= h - 68.0 && p.y <= h - 62.0) {
            let fill = clamp(camera.hud3.z, 0.0, 1.0) * 200.0;
            return vec4(select(vec3(0.14, 0.16, 0.2), vec3(1.0, 0.48, 0.15), p.x - rx0 < fill), 0.9);
        }
        discard;
    }
    let q = abs(p.xy - camera.hud.xy * 0.5);
    if ((q.x < 1.0 && q.y > 3.0 && q.y < 9.0) || (q.y < 1.0 && q.x > 3.0 && q.x < 9.0)) {
        return vec4(0.85, 0.98, 1.0, 0.9);
    }
    // Ground status and horizontal speed in FPS mode.
    if (p.x > 24.0 && p.x < 32.0 && p.y > h - 40.0 && p.y < h - 24.0) {
        return vec4(mix(vec3(1.0, 0.55, 0.22), vec3(0.2, 0.9, 0.65), camera.hud.w), 0.9);
    }
    if (p.x > 40.0 && p.x < 160.0 && p.y > h - 32.0 && p.y < h - 28.0) {
        return vec4(
            select(vec3(0.15, 0.25, 0.3), vec3(0.3, 0.8, 1.0), p.x - 40.0 < clamp(camera.hud.z / 18.0, 0.0, 1.0) * 120.0),
            0.9
        );
    }
    discard;
}
