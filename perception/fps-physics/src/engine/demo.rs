use super::{
    EntitySpec, JointKind, JointMotor, JointSpec, LinearPath, Motion, Scene, ShapeSpec,
    TextureKind, VehicleSpec, ZoneEffect,
};

pub(crate) fn car_chassis_shape(with_spoiler: bool) -> ShapeSpec {
    let body = vec![
        [-0.90, -0.30, -2.15],
        [0.90, -0.30, -2.15],
        [-0.90, -0.30, 2.15],
        [0.90, -0.30, 2.15],
        [-0.92, 0.22, -2.15],
        [0.92, 0.22, -2.15],
        [-0.92, 0.22, 1.15],
        [0.92, 0.22, 1.15],
        [-0.86, 0.08, 2.15],
        [0.86, 0.08, 2.15],
    ];
    let cabin = vec![
        [-0.78, 0.20, -1.42],
        [0.78, 0.20, -1.42],
        [-0.78, 0.20, 0.82],
        [0.78, 0.20, 0.82],
        [-0.64, 0.62, -0.85],
        [0.64, 0.62, -0.85],
        [-0.64, 0.62, 0.24],
        [0.64, 0.62, 0.24],
    ];
    let mut parts = vec![body, cabin];
    if with_spoiler {
        parts.push(vec![
            [-0.88, 0.42, -2.12],
            [0.88, 0.42, -2.12],
            [-0.88, 0.42, -1.78],
            [0.88, 0.42, -1.78],
            [-0.90, 0.50, -2.14],
            [0.90, 0.50, -2.14],
            [-0.90, 0.50, -1.80],
            [0.90, 0.50, -1.80],
        ]);
    }
    ShapeSpec::Compound { parts }
}

fn make_car_entity(
    id: u32,
    position: [f32; 3],
    color: [f32; 3],
    density: f32,
    gravity_scale: f32,
    with_spoiler: bool,
) -> EntitySpec {
    let mut car = EntitySpec::cuboid(id, position, [0.9, 0.35, 2.15]);
    car.shape = car_chassis_shape(with_spoiler);
    car.motion = Motion::Dynamic;
    car.density = density;
    car.friction = 0.35;
    car.restitution = 0.05;
    car.linear_damping = 0.02;
    car.angular_damping = 0.15;
    car.gravity_scale = gravity_scale;
    car.color = color;
    car.texture = TextureKind::Solid;
    car
}
/// The viewer and agent scene loader use the same physical scene; no visual-only obstacles.
pub fn demo_scene() -> Scene {
    let mut scene = Scene::flat();
    scene.config.extra_jumps = 1;
    scene.config.wall_jump_enabled = true;
    scene.config.wall_run_enabled = true;
    scene.config.ledge_mantle_enabled = true;
    scene.spawn = [0., 0.02, -9.];
    scene.entities[0].shape = ShapeSpec::Box {
        half: [25., 1., 25.],
    };
    scene.entities[0].color = [0.12, 0.19, 0.26];
    let walls = [
        ([-25., 2., 0.], [0.4, 3., 25.]),
        ([25., 2., 0.], [0.4, 3., 25.]),
        ([0., 2., 25.], [25., 3., 0.4]),
        ([0., 2., -25.], [25., 3., 0.4]),
    ];
    for (i, (position, half)) in walls.into_iter().enumerate() {
        let mut e = EntitySpec::cuboid(i as u32 + 2, position, half);
        e.color = [0.18, 0.25, 0.34];
        scene.entities.push(e);
    }
    let mut ramp = EntitySpec::mesh(
        10,
        vec![
            [-9., 0., 1.],
            [-4., 0., 1.],
            [-9., 0., 9.],
            [-4., 0., 9.],
            [-9., 3., 9.],
            [-4., 3., 9.],
        ],
        vec![
            [0, 4, 1],
            [1, 4, 5],
            [0, 2, 4],
            [1, 5, 3],
            [2, 3, 5],
            [2, 5, 4],
            [0, 1, 2],
            [1, 3, 2],
        ],
    );
    ramp.color = [0.12, 0.68, 0.58];
    scene.entities.push(ramp);
    let mut steep = EntitySpec::mesh(
        11,
        vec![
            [-16., 0., 2.],
            [-12., 0., 2.],
            [-16., 6., 5.],
            [-12., 6., 5.],
        ],
        vec![[0, 2, 1], [1, 2, 3]],
    );
    steep.color = [0.72, 0.24, 0.19];
    scene.entities.push(steep);
    for i in 0..8 {
        let height = (i + 1) as f32 * 0.25;
        let mut e = EntitySpec::cuboid(
            20 + i,
            [5., height * 0.5, 2.5 + i as f32 * 0.75],
            [1.7, height * 0.5, 0.375],
        );
        e.color = [0.16, 0.56, 0.82];
        scene.entities.push(e);
    }
    let mut roof = EntitySpec::cuboid(30, [0., 1.7, 5.], [1.3, 0.45, 2.]);
    roof.color = [0.5, 0.36, 0.78];
    scene.entities.push(roof);
    let mut rail = EntitySpec::cuboid(40, [-2., 0.6, 13.], [2., 0.3, 2.]);
    rail.motion = Motion::Kinematic;
    rail.path_ease = true;
    rail.path = Some(LinearPath {
        end: [6., 0.6, 13.],
        period_ticks: 960,
    });
    rail.color = [0.88, 0.55, 0.14];
    scene.entities.push(rail);
    let mut turntable = EntitySpec::cuboid(41, [-10., 0.3, 14.], [3., 0.3, 3.]);
    turntable.motion = Motion::Kinematic;
    turntable.angular_velocity = [0., 0.5, 0.];
    turntable.color = [0.84, 0.39, 0.15];
    scene.entities.push(turntable);
    for level in 0..4 {
        for x in 0..(4 - level) {
            let id = 100 + level * 4 + x;
            let mut e = EntitySpec::cuboid(
                id,
                [
                    9. + x as f32 * 1.05 + level as f32 * 0.5,
                    0.55 + level as f32 * 1.03,
                    -1.,
                ],
                [0.5; 3],
            );
            e.motion = Motion::Dynamic;
            e.density = 80.;
            e.color = [0.88, 0.53, 0.19];
            scene.entities.push(e);
        }
    }
    for i in 0..5 {
        let mut e = EntitySpec::cuboid(
            150 + i,
            [-7. + i as f32 * 1.5, 2. + i as f32 * 0.4, -3.],
            [0.5; 3],
        );
        e.shape = ShapeSpec::Sphere { radius: 0.45 };
        e.motion = Motion::Dynamic;
        e.restitution = 0.35;
        e.color = [0.45, 0.65, 0.93];
        scene.entities.push(e);
    }
    // Cylinders and cones
    for i in 0..3 {
        let mut cyl = EntitySpec::cuboid(160 + i, [11. + i as f32 * 1.4, 0.8, 7.], [0.4; 3]);
        cyl.shape = ShapeSpec::Cylinder {
            half_height: 0.6,
            radius: 0.4,
        };
        cyl.motion = Motion::Dynamic;
        cyl.color = [0.86, 0.35, 0.58];
        scene.entities.push(cyl);

        let mut cone = EntitySpec::cuboid(165 + i, [11. + i as f32 * 1.4, 0.8, 9.5], [0.4; 3]);
        cone.shape = ShapeSpec::Cone {
            half_height: 0.6,
            radius: 0.45,
        };
        cone.motion = Motion::Dynamic;
        cone.color = [0.95, 0.75, 0.25];
        scene.entities.push(cone);
    }
    // Fluid water volume with floating cork crate and heavy metal barrel
    let mut water = EntitySpec::cuboid(400, [-13., 1.2, -13.], [3.5, 1.2, 3.5]);
    water.sensor = true;
    water.color = [0.14, 0.56, 0.88];
    water.texture = TextureKind::Water;
    water.zone = Some(ZoneEffect::Fluid {
        density: 1000.,
        linear_drag: 3.5,
        angular_drag: 2.5,
        flow: [0.4, 0., 0.],
    });
    scene.entities.push(water);
    let mut cork = EntitySpec::cuboid(401, [-13.5, 1.0, -13.5], [0.5, 0.5, 0.5]);
    cork.motion = Motion::Dynamic;
    cork.density = 180.;
    cork.color = [0.82, 0.66, 0.36];
    cork.texture = TextureKind::Wood;
    scene.entities.push(cork);
    let mut anchor_cyl = EntitySpec::cuboid(402, [-12., 1.5, -12.5], [0.35; 3]);
    anchor_cyl.shape = ShapeSpec::Cylinder {
        half_height: 0.45,
        radius: 0.35,
    };
    anchor_cyl.motion = Motion::Dynamic;
    anchor_cyl.density = 2400.;
    anchor_cyl.color = [0.35, 0.4, 0.48];
    anchor_cyl.texture = TextureKind::Metal;
    scene.entities.push(anchor_cyl);
    // Low-friction ice rink strip
    let mut ice = EntitySpec::cuboid(410, [11., 0.04, -15.], [5., 0.04, 2.5]);
    ice.friction = 0.02;
    ice.color = [0.65, 0.9, 1.0];
    ice.texture = TextureKind::Ice;
    scene.entities.push(ice);
    // Conveyor feeding a bounce pad
    let mut belt = EntitySpec::cuboid(411, [16., 0.1, -9.], [1.5, 0.1, 4.]);
    belt.surface_velocity = [0., 0., 4.5];
    belt.color = [0.22, 0.24, 0.28];
    belt.texture = TextureKind::Metal;
    scene.entities.push(belt);
    let mut pad_base = EntitySpec::cuboid(412, [16., 0.15, -4.], [1.4, 0.15, 1.4]);
    pad_base.color = [0.35, 0.88, 0.25];
    scene.entities.push(pad_base);
    let mut pad_zone = EntitySpec::cuboid(413, [16., 0.55, -4.], [1.3, 0.3, 1.3]);
    pad_zone.sensor = true;
    pad_zone.zone = Some(ZoneEffect::BouncePad {
        velocity: [0., 13., 0.],
        preserve_horizontal: true,
    });
    scene.entities.push(pad_zone);
    // Updraft wind column and low-gravity field
    let mut wind = EntitySpec::cuboid(414, [16., 3.5, 15.], [1.8, 3.5, 1.8]);
    wind.sensor = true;
    wind.zone = Some(ZoneEffect::Wind {
        force: [0., 2200., 0.],
        drag: 1.5,
    });
    scene.entities.push(wind);
    let mut low_g = EntitySpec::cuboid(415, [-16., 2.5, 16.], [2.5, 2.5, 2.5]);
    low_g.sensor = true;
    low_g.zone = Some(ZoneEffect::Gravity {
        gravity: [0., -3.0, 0.],
    });
    scene.entities.push(low_g);
    // Climbable ladder tower
    let mut tower = EntitySpec::cuboid(416, [0., 2.5, 19.], [1.5, 2.5, 1.5]);
    tower.color = [0.42, 0.45, 0.52];
    scene.entities.push(tower);
    let mut ladder = EntitySpec::cuboid(417, [0., 2.5, 17.2], [0.8, 2.5, 0.35]);
    ladder.sensor = true;
    ladder.zone = Some(ZoneEffect::Climbable { speed: 5.0 });
    scene.entities.push(ladder);
    // Wall-run corridor
    for (idx, x) in [-19.5, -16.0].into_iter().enumerate() {
        let mut wall = EntitySpec::cuboid(418 + idx as u32, [x, 2.5, 1.5], [0.3, 2.5, 5.]);
        wall.color = [0.28, 0.46, 0.72];
        scene.entities.push(wall);
    }
    // Motorized windmill (revolute joint)
    let mut hub = EntitySpec::cuboid(420, [-15., 3.2, -4.], [0.35, 0.35, 0.35]);
    hub.color = [0.3, 0.3, 0.35];
    scene.entities.push(hub);
    let mut blade = EntitySpec::cuboid(421, [-15., 3.2, -3.2], [2.4, 0.2, 0.12]);
    blade.motion = Motion::Dynamic;
    blade.gravity_scale = 0.;
    blade.color = [0.95, 0.45, 0.2];
    scene.entities.push(blade);
    scene.joints.push(JointSpec {
        id: 1,
        entity1: 420,
        entity2: 421,
        anchor1: [0., 0., 0.8],
        anchor2: [0., 0., 0.],
        contacts_enabled: false,
        break_impulse: None,
        kind: JointKind::Revolute {
            axis: [0., 0., 1.],
            limits: None,
            motor: Some(JointMotor {
                target_pos: 0.,
                target_vel: 2.5,
                stiffness: 0.,
                damping: 25.,
                max_force: Some(500.),
            }),
        },
    });
    // Pendulum wrecking ball (rope joint)
    let mut pivot = EntitySpec::cuboid(422, [2., 6., -16.], [0.25, 0.25, 0.25]);
    pivot.color = [0.3, 0.3, 0.3];
    scene.entities.push(pivot);
    let mut ball = EntitySpec::cuboid(423, [5., 4.5, -16.], [0.6; 3]);
    ball.shape = ShapeSpec::Sphere { radius: 0.6 };
    ball.motion = Motion::Dynamic;
    ball.density = 600.;
    ball.color = [0.22, 0.22, 0.26];
    scene.entities.push(ball);
    scene.joints.push(JointSpec {
        id: 2,
        entity1: 422,
        entity2: 423,
        anchor1: [0., 0., 0.],
        anchor2: [0., 0., 0.],
        contacts_enabled: false,
        break_impulse: None,
        kind: JointKind::Rope { max_distance: 3.5 },
    });
    // Spring bounce platform
    let mut spring_base = EntitySpec::cuboid(424, [-6., 0.1, -16.], [1.0, 0.1, 1.0]);
    spring_base.color = [0.3, 0.35, 0.4];
    scene.entities.push(spring_base);
    let mut spring_pad = EntitySpec::cuboid(425, [-6., 1.1, -16.], [1.0, 0.15, 1.0]);
    spring_pad.motion = Motion::Dynamic;
    spring_pad.lock_rotations = true;
    spring_pad.color = [0.9, 0.8, 0.2];
    scene.entities.push(spring_pad);
    scene.joints.push(JointSpec {
        id: 3,
        entity1: 424,
        entity2: 425,
        anchor1: [0., 0.1, 0.],
        anchor2: [0., -0.15, 0.],
        contacts_enabled: true,
        break_impulse: None,
        kind: JointKind::Spring {
            rest_length: 0.9,
            stiffness: 1800.,
            damping: 80.,
        },
    });
    // Destructible glass/brick crate
    let mut fragile = EntitySpec::cuboid(426, [8.5, 1.0, 1.8], [0.9, 1.0, 0.25]);
    fragile.motion = Motion::Dynamic;
    fragile.density = 120.;
    fragile.break_impulse = Some(60.);
    fragile.color = [0.85, 0.28, 0.28];
    scene.entities.push(fragile);

    let mut trigger = EntitySpec::cuboid(200, [0., 1., 10.], [2., 1., 0.3]);
    trigger.sensor = true;
    scene.entities.push(trigger);
    scene
        .actors
        .push(super::ActorSpec::new(300, [-3., 0.02, -6.]));
    scene
        .actors
        .push(super::ActorSpec::new(301, [3., 0.02, -5.]));
    // Drivable sports car parked ahead of spawn (gravity-scaled for 1G suspension in 20 m/s^2 FPS lab)
    scene.entities.push(make_car_entity(
        500,
        [0.0, 0.72, -4.5],
        [0.88, 0.18, 0.16],
        275.0,
        9.81 / 20.0,
        false,
    ));
    scene.vehicles.push(VehicleSpec::sports_rwd(1, 500));
    scene
}

/// Dedicated 1G automotive proving ground with three vehicle presets,
/// slalom cones, suspension bumps, jump ramp, ice skidpad, gravel patch and crash wall.
pub fn driving_scene() -> Scene {
    let mut scene = Scene::flat();
    scene.config.gravity = 9.81;
    scene.config.extra_jumps = 1;
    scene.spawn = [-8.5, 0.02, -18.0];

    // 300 m x 300 m asphalt proving ground
    scene.entities[0].shape = ShapeSpec::Box {
        half: [150., 1., 150.],
    };
    scene.entities[0].friction = 0.75;
    scene.entities[0].color = [0.16, 0.17, 0.19];
    scene.entities[0].texture = TextureKind::Asphalt;
    scene.entities[0].texture_scale = 0.6;

    // Perimeter concrete barriers
    let barriers = [
        ([-150., 1.4, 0.], [0.6, 1.4, 150.]),
        ([150., 1.4, 0.], [0.6, 1.4, 150.]),
        ([0., 1.4, 150.], [150., 1.4, 0.6]),
        ([0., 1.4, -150.], [150., 1.4, 0.6]),
    ];
    for (i, (pos, half)) in barriers.into_iter().enumerate() {
        let mut b = EntitySpec::cuboid(2 + i as u32, pos, half);
        b.color = [0.46, 0.48, 0.52];
        b.texture = TextureKind::Concrete;
        scene.entities.push(b);
    }

    // Three distinct vehicles at the starting grid
    scene.entities.push(make_car_entity(
        501,
        [0.0, 0.72, -16.0],
        [0.88, 0.18, 0.16],
        275.0,
        1.0,
        false,
    ));
    scene.vehicles.push(VehicleSpec::sports_rwd(1, 501));

    scene.entities.push(make_car_entity(
        502,
        [5.5, 0.80, -16.0],
        [0.16, 0.42, 0.90],
        290.0,
        1.0,
        false,
    ));
    scene.vehicles.push(VehicleSpec::rally_awd(2, 502));

    scene.entities.push(make_car_entity(
        503,
        [-5.5, 0.72, -16.0],
        [0.95, 0.48, 0.10],
        265.0,
        1.0,
        true,
    ));
    scene.vehicles.push(VehicleSpec::drift_car(3, 503));

    // Slalom cones straight ahead (knockable dynamic cones)
    for i in 0..7u32 {
        let z = 12.0 + i as f32 * 12.0;
        let x = if i % 2 == 0 { -2.2 } else { 2.2 };
        let mut cone = EntitySpec::cuboid(600 + i, [x, 0.38, z], [0.25; 3]);
        cone.shape = ShapeSpec::Cone {
            half_height: 0.38,
            radius: 0.24,
        };
        cone.motion = Motion::Dynamic;
        cone.density = 35.0;
        cone.friction = 0.6;
        cone.color = [0.98, 0.42, 0.08];
        scene.entities.push(cone);
    }

    // Suspension washboard strip on the right lane (x = 18)
    for i in 0..10u32 {
        let z = 8.0 + i as f32 * 5.2;
        let (x, half_x) = match i % 3 {
            0 => (16.4, 1.3),
            1 => (19.6, 1.3),
            _ => (18.0, 2.8),
        };
        let mut bump = EntitySpec::cuboid(620 + i, [x, 0.065, z], [half_x, 0.065, 0.45]);
        bump.friction = 0.75;
        bump.color = if i % 2 == 0 {
            [0.92, 0.78, 0.14]
        } else {
            [0.24, 0.26, 0.30]
        };
        scene.entities.push(bump);
    }

    // Smooth jump ramp and landing slope on the left lane (x = -20)
    let mut launch_ramp = EntitySpec::mesh(
        640,
        vec![
            [-24., 0., 22.],
            [-16., 0., 22.],
            [-24., 0., 38.],
            [-16., 0., 38.],
            [-24., 2.8, 38.],
            [-16., 2.8, 38.],
        ],
        vec![
            [0, 4, 1],
            [1, 4, 5],
            [0, 2, 4],
            [1, 5, 3],
            [2, 3, 5],
            [2, 5, 4],
            [0, 1, 2],
            [1, 3, 2],
        ],
    );
    launch_ramp.friction = 0.78;
    launch_ramp.color = [0.22, 0.62, 0.56];
    scene.entities.push(launch_ramp);

    let mut land_ramp = EntitySpec::mesh(
        641,
        vec![
            [-24., 0., 50.],
            [-16., 0., 50.],
            [-24., 2.4, 50.],
            [-16., 2.4, 50.],
            [-24., 0., 68.],
            [-16., 0., 68.],
        ],
        vec![
            [2, 4, 3],
            [3, 4, 5],
            [0, 4, 2],
            [1, 3, 5],
            [0, 2, 1],
            [1, 2, 3],
            [0, 1, 4],
            [1, 5, 4],
        ],
    );
    land_ramp.friction = 0.78;
    land_ramp.color = [0.22, 0.54, 0.66];
    scene.entities.push(land_ramp);

    // Large low-friction ice skidpad (x = 56, z = 10)
    let mut ice = EntitySpec::cuboid(650, [56.0, 0.03, 10.0], [26.0, 0.03, 26.0]);
    ice.friction = 0.08;
    ice.color = [0.64, 0.86, 0.96];
    ice.texture = TextureKind::Ice;
    scene.entities.push(ice);
    let mut skid_center = EntitySpec::cuboid(651, [56.0, 1.0, 10.0], [1.2, 1.0, 1.2]);
    skid_center.shape = ShapeSpec::Cylinder {
        half_height: 1.0,
        radius: 1.4,
    };
    skid_center.color = [0.92, 0.25, 0.22];
    skid_center.texture = TextureKind::Hazard;
    scene.entities.push(skid_center);

    // Gravel / dirt rally area (x = -58, z = 12)
    let mut gravel = EntitySpec::cuboid(652, [-58.0, 0.03, 12.0], [24.0, 0.03, 34.0]);
    gravel.friction = 0.42;
    gravel.color = [0.48, 0.36, 0.24];
    gravel.texture = TextureKind::Gravel;
    scene.entities.push(gravel);

    // High-speed hairpin curbs & guide wall at z = 108
    for i in 0..12u32 {
        let x = -44.0 + i as f32 * 8.0;
        let mut curb = EntitySpec::cuboid(660 + i, [x, 0.05, 106.0], [3.8, 0.05, 1.2]);
        curb.friction = 0.85;
        curb.color = [0.88, 0.16, 0.16];
        curb.texture = TextureKind::Curb;
        scene.entities.push(curb);
    }

    // Breakable crash-test wall at z = 96
    for row in 0..3u32 {
        for col in 0..4u32 {
            let id = 680 + row * 4 + col;
            let mut blk = EntitySpec::cuboid(
                id,
                [-2.4 + col as f32 * 1.6, 0.45 + row as f32 * 0.92, 96.0],
                [0.75, 0.44, 0.35],
            );
            blk.motion = Motion::Dynamic;
            blk.density = 90.0;
            blk.break_impulse = Some(160.0);
            blk.color = if (row + col).is_multiple_of(2) {
                [0.85, 0.30, 0.24]
            } else {
                [0.92, 0.72, 0.26]
            };
            blk.texture = TextureKind::Brick;
            scene.entities.push(blk);
        }
    }

    // Shallow wading water trough (x = -36, z = -46)
    let mut water = EntitySpec::cuboid(700, [-36.0, 0.35, -46.0], [7.0, 0.35, 14.0]);
    water.sensor = true;
    water.color = [0.14, 0.56, 0.88];
    water.texture = TextureKind::Water;
    water.zone = Some(ZoneEffect::Fluid {
        density: 1000.0,
        linear_drag: 2.2,
        angular_drag: 1.5,
        flow: [0.0, 0.0, 0.0],
    });
    scene.entities.push(water);

    scene
}
