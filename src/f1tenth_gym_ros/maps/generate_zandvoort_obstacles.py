#!/usr/bin/env python3
"""
Generate Zandvoort_obs_map.png and Zandvoort_obs_map.yaml with 5 distinct
geometric obstacles (circle, triangle, square, diamond, hexagon) placed in
5 different locations within the track, plus Zandvoort_obstacles.json metadata.
"""

import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw
import yaml


def main():
    maps_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(maps_dir, '..', '..', '..'))
    base_yaml_path = os.path.join(maps_dir, 'Zandvoort_map.yaml')
    base_png_path = os.path.join(maps_dir, 'Zandvoort_map.png')
    centerline_path = os.path.join(repo_root, 'src', 'waypoints', 'Zandvoort_centerline.csv')

    with open(base_yaml_path, 'r') as f:
        cfg = yaml.safe_load(f)

    res = float(cfg['resolution'])
    ox, oy = float(cfg['origin'][0]), float(cfg['origin'][1])

    img = Image.open(base_png_path).convert('L')
    arr = np.array(img)
    H, W = arr.shape

    def world_to_px(x, y):
        col = (x - ox) / res
        row = (H - 1) - (y - oy) / res
        return col, row

    pts = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
    xy = pts[:, :2]
    diffs = np.diff(xy, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s_arr = np.concatenate([[0.0], np.cumsum(ds)])

    def pose_at_s(s_target):
        idx = int(np.searchsorted(s_arr, s_target)) - 1
        idx = max(0, min(len(s_arr) - 2, idx))
        t = (s_target - s_arr[idx]) / max(1e-9, s_arr[idx + 1] - s_arr[idx])
        x = float(xy[idx, 0] + t * (xy[idx + 1, 0] - xy[idx, 0]))
        y = float(xy[idx, 1] + t * (xy[idx + 1, 1] - xy[idx, 1]))
        dx = float(xy[idx + 1, 0] - xy[idx, 0])
        dy = float(xy[idx + 1, 1] - xy[idx, 1])
        theta = math.atan2(dy, dx)
        return x, y, theta

    # 5 distinct shapes at 5 well-spaced straight/gentle spots around the 387.5m track.
    # Offset by +/- 0.42m from centerline (track half-width ~1.05m) so every obstacle
    # sits clearly inside the track without touching the wall and leaves ~1.20m open lane.
    obstacle_specs = [
        {'id': 1, 'shape': 'circle',   's': 50.3,  'lat': +0.42, 'radius': 0.28, 'color': [0.95, 0.20, 0.20]},
        {'id': 2, 'shape': 'triangle', 's': 110.9, 'lat': -0.42, 'radius': 0.34, 'color': [0.95, 0.75, 0.10]},
        {'id': 3, 'shape': 'square',   's': 195.3, 'lat': +0.42, 'radius': 0.27, 'color': [0.15, 0.80, 0.35]},
        {'id': 4, 'shape': 'diamond',  's': 255.5, 'lat': -0.42, 'radius': 0.32, 'color': [0.75, 0.25, 0.95]},
        {'id': 5, 'shape': 'hexagon',  's': 364.6, 'lat': +0.42, 'radius': 0.30, 'color': [0.10, 0.80, 0.90]},
    ]

    draw = ImageDraw.Draw(img)
    metadata = []

    for spec in obstacle_specs:
        cx_cl, cy_cl, theta = pose_at_s(spec['s'])
        nx, ny = -math.sin(theta), math.cos(theta)  # left normal
        cx = cx_cl + spec['lat'] * nx
        cy = cy_cl + spec['lat'] * ny
        r = spec['radius']
        shape = spec['shape']

        vertices_world = []
        if shape == 'circle':
            col, row = world_to_px(cx, cy)
            r_px = r / res
            draw.ellipse([col - r_px, row - r_px, col + r_px, row + r_px], fill=0)
            for k in range(24):
                ang = 2.0 * math.pi * k / 24.0
                vertices_world.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
        elif shape == 'triangle':
            for k in range(3):
                ang = theta + k * (2.0 * math.pi / 3.0)
                vertices_world.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
            poly_px = [world_to_px(vx, vy) for vx, vy in vertices_world]
            draw.polygon(poly_px, fill=0)
        elif shape == 'square':
            # Axis-aligned with track heading
            half = r
            corners_local = [(-half, -half), (half, -half), (half, half), (-half, half)]
            ct, st = math.cos(theta), math.sin(theta)
            for lx, ly in corners_local:
                vertices_world.append([cx + lx * ct - ly * st, cy + lx * st + ly * ct])
            poly_px = [world_to_px(vx, vy) for vx, vy in vertices_world]
            draw.polygon(poly_px, fill=0)
        elif shape == 'diamond':
            # Rotated 45 deg relative to track heading (rhombus)
            ct, st = math.cos(theta), math.sin(theta)
            corners_local = [(r * 1.1, 0.0), (0.0, r * 0.85), (-r * 1.1, 0.0), (0.0, -r * 0.85)]
            for lx, ly in corners_local:
                vertices_world.append([cx + lx * ct - ly * st, cy + lx * st + ly * ct])
            poly_px = [world_to_px(vx, vy) for vx, vy in vertices_world]
            draw.polygon(poly_px, fill=0)
        elif shape == 'hexagon':
            for k in range(6):
                ang = theta + k * (2.0 * math.pi / 6.0)
                vertices_world.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
            poly_px = [world_to_px(vx, vy) for vx, vy in vertices_world]
            draw.polygon(poly_px, fill=0)

        metadata.append({
            'id': spec['id'],
            'shape': shape,
            's': spec['s'],
            'lat': spec['lat'],
            'x': round(cx, 4),
            'y': round(cy, 4),
            'theta': round(theta, 4),
            'radius': r,
            'color': spec['color'],
            'vertices': [[round(vx, 4), round(vy, 4)] for vx, vy in vertices_world],
        })

    out_png = os.path.join(maps_dir, 'Zandvoort_obs_map.png')
    out_yaml = os.path.join(maps_dir, 'Zandvoort_obs_map.yaml')
    out_json = os.path.join(maps_dir, 'Zandvoort_obstacles.json')

    img.save(out_png)

    obs_cfg = dict(cfg)
    obs_cfg['image'] = 'Zandvoort_obs_map.png'
    with open(out_yaml, 'w') as f:
        yaml.safe_dump(obs_cfg, f, sort_keys=False)

    with open(out_json, 'w') as f:
        json.dump(metadata, f, indent=2)

    # Verify clearance on the open side of each obstacle
    new_arr = np.array(img)
    print(f'Saved {out_png}, {out_yaml}, {out_json}')
    for m in metadata:
        cx_cl, cy_cl, theta = pose_at_s(m['s'])
        nx, ny = -math.sin(theta), math.cos(theta)
        # Measure open lane width from obstacle edge towards the opposite wall
        sign_open = -1.0 if m['lat'] > 0 else 1.0
        free_steps = 0
        # Scan across track from -1.05 to +1.05
        free_run = 0
        max_free_run = 0
        for d in np.arange(-1.15, 1.15, 0.02):
            c, r_px = world_to_px(cx_cl + d * nx, cy_cl + d * ny)
            ci, ri = int(round(c)), int(round(r_px))
            if 0 <= ri < H and 0 <= ci < W and new_arr[ri, ci] >= 200:
                free_run += 1
                if free_run > max_free_run:
                    max_free_run = free_run
            else:
                free_run = 0
        open_width = max_free_run * 0.02
        print(
            f"  Obstacle {m['id']} ({m['shape']:8s}) at s={m['s']:5.1f}m "
            f"({m['x']:6.2f}, {m['y']:6.2f}), lat={m['lat']:+.2f}m -> max open lane = {open_width:.2f}m"
        )


if __name__ == '__main__':
    main()
