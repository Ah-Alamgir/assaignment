#!/usr/bin/env python3
"""
F1TENTH Multi-Car Overtaking & Obstacle Avoidance Benchmark
Track: Circuit Zandvoort with 5 shaped obstacles (Circle, Triangle, Square, Diamond, Hexagon)
Cars: 5 total (Main/Ego car last at s=0m + 4 Opponent cars at s=5m, 10m, 15m, 20m)
"""

import os
import sys
import math
import time
import gym
import f110_gym
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'controllers'))
from controllers.racing_controller import TrackMap, OpponentController, OvertakingEgoController


def run_benchmark(target_laps=3):
    sys.stdout.write("=" * 68 + "\n")
    sys.stdout.write("🏎️  F1TENTH 5-Car Overtaking & 5-Obstacle Benchmark\n")
    sys.stdout.write("📍 Track: Circuit Zandvoort (5 Shaped Obstacles)\n")
    sys.stdout.write("🚗 Grid : 5 cars spaced 5.0 m apart | Main car starts LAST\n")
    sys.stdout.write("👨‍💻 Student: Alamgir Abu Hanif (Group 4)\n")
    sys.stdout.write("=" * 68 + "\n\n")
    sys.stdout.flush()

    map_path = os.path.join(BASE_DIR, 'src', 'f1tenth_gym_ros', 'maps', 'Zandvoort_obs_map')
    env = gym.make(
        'f110_gym:f110-v0',
        map=map_path,
        map_ext='.png',
        num_agents=5,
        disable_env_checker=True,
    ).unwrapped

    # Exact 5.0 m starting grid spacing along Zandvoort start straight; Ego is last (s=0m)
    init_poses = np.array([
        [0.000,  0.000, 1.195],  # Ego (main car, last, s=0m)
        [1.835,  4.651, 1.195],  # Opponent 1 (s=5m)
        [3.668,  9.303, 1.196],  # Opponent 2 (s=10m)
        [5.498, 13.956, 1.196],  # Opponent 3 (s=15m)
        [7.328, 18.609, 1.196],  # Opponent 4 (s=20m)
    ], dtype=np.float64)

    obs, _, done, _ = env.reset(init_poses)

    track = TrackMap()
    ego_ctrl = OvertakingEgoController(track)
    opp_ctrls = [
        OpponentController(track, car_id=1, base_speed=3.5, preferred_lane=-0.28),
        OpponentController(track, car_id=2, base_speed=3.6, preferred_lane=+0.28),
        OpponentController(track, car_id=3, base_speed=3.7, preferred_lane=-0.28),
        OpponentController(track, car_id=4, base_speed=3.8, preferred_lane=+0.28),
    ]

    scan_fov = 4.7
    scan_beams = 1080
    angle_min = -scan_fov / 2.0
    angle_inc = scan_fov / scan_beams

    theta0 = 1.195
    cos_t0 = math.cos(theta0)
    sin_t0 = math.sin(theta0)

    step = 0
    prev_s = 0.0
    total_lap_dist = 0.0
    prev_x, prev_y = 0.0, 0.0
    lap_start_time = 0.0
    completed_laps = 0
    lap_times = []
    best_lap_time = float('inf')
    best_lap_num = 0
    overtaken_cars = set()
    prev_ds = [5.0, 10.0, 15.0, 20.0]
    min_car_dist = float('inf')
    min_speeds = [float('inf')] * 5

    start_wall_time = time.time()

    while not np.any(env.collisions) and completed_laps < target_laps:
        poses = [
            (float(obs['poses_x'][k]), float(obs['poses_y'][k]), float(obs['poses_theta'][k]))
            for k in range(5)
        ]
        actions = np.zeros((5, 2), dtype=np.float64)

        actions[0, 0], actions[0, 1] = ego_ctrl.act(
            poses[0], obs['scans'][0], opp_poses=poses[1:],
            angle_min=angle_min, angle_inc=angle_inc,
        )
        for k in range(4):
            others = [poses[j] for j in range(5) if j != (k + 1)]
            actions[k + 1, 0], actions[k + 1, 1] = opp_ctrls[k].act(
                poses[k + 1], obs['scans'][k + 1], other_poses=others,
                angle_min=angle_min, angle_inc=angle_inc,
            )

        obs, _, done, _ = env.step(actions)
        step += 1

        # Track clearances & speeds
        for i in range(5):
            if step > 200:
                v_i = abs(float(obs['linear_vels_x'][i]))
                if v_i < min_speeds[i]:
                    min_speeds[i] = v_i
            for j in range(i + 1, 5):
                cd = math.hypot(
                    float(obs['poses_x'][i]) - float(obs['poses_x'][j]),
                    float(obs['poses_y'][i]) - float(obs['poses_y'][j]),
                )
                if cd < min_car_dist:
                    min_car_dist = cd

        # Track overtakes
        x = float(obs['poses_x'][0])
        y = float(obs['poses_y'][0])
        s_ego, _, _, _ = track.project(x, y)
        for k in range(4):
            s_opp, _, _, _ = track.project(float(obs['poses_x'][k + 1]), float(obs['poses_y'][k + 1]))
            ds = track.forward_dist(s_ego, s_opp)
            if prev_ds[k] > 0.0 and ds <= 0.0 and abs(prev_ds[k] - ds) < 10.0:
                overtaken_cars.add(k + 1)
                sys.stdout.write(
                    f"\n🚀 [t={step * 0.01:5.1f}s] Main car overtook Opponent {k + 1} "
                    f"at s={s_ego:.1f}m ({len(overtaken_cars)}/4 overtaken)\n"
                )
                sys.stdout.flush()
            prev_ds[k] = ds

        total_lap_dist += math.hypot(x - prev_x, y - prev_y)
        prev_x, prev_y = x, y

        s_curr = x * cos_t0 + y * sin_t0
        d_lat = abs(-x * sin_t0 + y * cos_t0)
        curr_sim_time = step * 0.01

        if prev_s < 0.0 and s_curr >= 0.0 and d_lat < 2.5 and total_lap_dist > 200.0:
            completed_laps += 1
            lap_time = curr_sim_time - lap_start_time
            lap_times.append(lap_time)
            if lap_time < best_lap_time:
                best_lap_time = lap_time
                best_lap_num = completed_laps
            avg_speed = total_lap_dist / lap_time
            sys.stdout.write(
                "\n" + "=" * 68 + "\n"
                f"🏁 LAP {completed_laps}/{target_laps} COMPLETED! | "
                f"Time: {lap_time:6.2f}s | Avg: {avg_speed:4.2f} m/s | "
                f"Overtaken: {len(overtaken_cars)}/4\n"
                + "=" * 68 + "\n"
            )
            sys.stdout.flush()
            lap_start_time = curr_sim_time
            total_lap_dist = 0.0

        prev_s = s_curr

    elapsed_wall = time.time() - start_wall_time
    sys.stdout.write("\n" + "=" * 68 + "\n")
    if np.any(env.collisions):
        sys.stdout.write(f"❌ COLLISION OCCURRED at step {step} (sim time {step * 0.01:.2f}s): {env.collisions}\n")
    else:
        sys.stdout.write(f"🏆 SUCCESS: {completed_laps} clean laps with 5 cars & 5 obstacles (0 collisions)!\n")
        sys.stdout.write(f"🚀 Overtaken opponents : {sorted(overtaken_cars)} ({len(overtaken_cars)}/4)\n")
        sys.stdout.write(f"📏 Min car-to-car dist : {min_car_dist:.3f} m\n")
        sys.stdout.write(f"⚡ Min car speeds (m/s): {[round(v, 2) for v in min_speeds]}\n")
        sys.stdout.write(f"⏱️  Best Lap            : {best_lap_time:.2f} s (Lap {best_lap_num})\n")
        sys.stdout.write(f"⏱️  Simulated in        : {elapsed_wall:.2f} s wall time\n")
    sys.stdout.write("=" * 68 + "\n")
    sys.stdout.flush()


if __name__ == '__main__':
    run_benchmark(3)
