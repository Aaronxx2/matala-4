struct Camera{vp:mat4x4<f32>,eye:vec4<f32>,hud:vec4<f32>}
@group(0) @binding(0) var<uniform> camera:Camera;
struct Varying{@builtin(position) position:vec4<f32>,@location(0) color:vec3<f32>}
@vertex fn vs(@location(0) position:vec3<f32>,@location(1) color:vec3<f32>)->Varying{var v:Varying;v.position=camera.vp*vec4(position,1);v.color=color;return v;}
@fragment fn fs(v:Varying)->@location(0) vec4<f32>{return vec4(v.color,1);}
