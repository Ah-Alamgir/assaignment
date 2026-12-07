#!/usr/bin/env python3
"""
Headless F1TENTH-style simulator for testing the Follow-the-Gap controller
without ROS. Re-implements the f1tenth_gym single-track vehicle model
(same parameters, PID actuator model, RK4 @ 100 Hz) and a 1080-beam / 4.7 rad
LiDAR ray-caster on the occupancy-grid map.

Usage:  python3 benchmark_lap.py [--laps 10] [--map Zandvoort_map] [--latency 2]
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'controllers'))
from controllers.ftg_core import FollowTheGap  # noqa: E402

# f1tenth_gym default vehicle parameters
P = dict(mu=1.0489, C_Sf=4.718, C_Sr=5.4562, lf=0.15875, lr=0.17145, h=0.074,
         m=3.74, I=0.04712, s_min=-0.4189, s_max=0.4189, sv_min=-3.2, sv_max=3.2,
         v_switch=7.319, a_max=9.51, v_min=-5.0, v_max=20.0, width=0.31, length=0.58)
G = 9.81


class Map:
    def __init__(self, yaml_path):
        meta = yaml.safe_load(open(yaml_path))
        img = np.array(Image.open(os.path.join(os.path.dirname(yaml_path), meta['image'])).convert('L'))
        img = np.flipud(img).astype(np.float32) / 255.0
        self.res = float(meta['resolution'])
        self.ox, self.oy = float(meta['origin'][0]), float(meta['origin'][1])
        self.free = img > 0.5                     # same 128 threshold as f1tenth_gym
        self.edt = distance_transform_edt(self.free) * self.res
        self.h, self.w = self.free.shape

    def dist(self, x, y):
        c = ((x - self.ox) / self.res).astype(np.int64)
        r = ((y - self.oy) / self.res).astype(np.int64)
        out = (c < 0) | (c >= self.w) | (r < 0) | (r >= self.h)
        c = np.clip(c, 0, self.w - 1)
        r = np.clip(r, 0, self.h - 1)
        d = self.edt[r, c]
        d[out] = 0.0
        return d

    def scan(self, x, y, th, n=1080, fov=4.7, max_r=30.0):
        ang = th - fov / 2 + np.arange(n) * (fov / (n - 1))
        ca, sa = np.cos(ang), np.sin(ang)
        t = np.zeros(n)
        active = np.ones(n, dtype=bool)
        for _ in range(80):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            d = self.dist(x + t[idx] * ca[idx], y + t[idx] * sa[idx])
            hit = d < self.res * 0.5
            active[idx[hit]] = False
            t[idx[~hit]] += np.maximum(d[~hit], self.res * 0.5)
            far = t > max_r
            active &= ~far
        return np.minimum(t, max_r)


def accl_constraints(v, a):
    pos = P['a_max'] * P['v_switch'] / v if v > P['v_switch'] else P['a_max']
    if (v <= P['v_min'] and a <= 0) or (v >= P['v_max'] and a >= 0):
        return 0.0
    return float(np.clip(a, -P['a_max'], pos))


def pid(speed, steer, cur_v, cur_d):
    diff = steer - cur_d
    sv = P['sv_max'] * np.sign(diff) if abs(diff) > 1e-4 else 0.0
    vd = speed - cur_v
    if cur_v > 0:
        kp = 10.0 * P['a_max'] / (P['v_max'] if vd > 0 else -P['v_min'])
    else:
        kp = 10.0 * P['a_max'] / (-P['v_min'] if vd > 0 else P['v_max'])
    return kp * vd, sv


def dyn(s, a, sv):
    x, y, d, v, psi, pd, beta = s
    lf, lr, h, mu, m, I = P['lf'], P['lr'], P['h'], P['mu'], P['m'], P['I']
    Csf, Csr = P['C_Sf'], P['C_Sr']
    if abs(v) < 0.5:
        lwb = lf + lr
        return np.array([v * math.cos(psi), v * math.sin(psi), sv, a,
                         v / lwb * math.tan(d),
                         a / lwb * math.tan(d) + v / (lwb * math.cos(d) ** 2) * sv, 0.0])
    gf = G * lr - a * h
    gr = G * lf + a * h
    L = lf + lr
    f5 = (-mu * m / (v * I * L) * (lf ** 2 * Csf * gf + lr ** 2 * Csr * gr) * pd
          + mu * m / (I * L) * (lr * Csr * gr - lf * Csf * gf) * beta
          + mu * m / (I * L) * lf * Csf * gf * d)
    f6 = ((mu / (v ** 2 * L) * (Csr * gr * lr - Csf * gf * lf) - 1) * pd
          - mu / (v * L) * (Csr * gr + Csf * gf) * beta
          + mu / (v * L) * Csf * gf * d)
    return np.array([v * math.cos(psi + beta), v * math.sin(psi + beta), sv, a, pd, f5, f6])


def step(s, speed, steer, dt=0.01):
    a, sv = pid(speed, steer, s[3], s[2])
    a = accl_constraints(s[3], a)
    if (s[2] <= P['s_min'] and sv <= 0) or (s[2] >= P['s_max'] and sv >= 0):
        sv = 0.0
    sv = float(np.clip(sv, P['sv_min'], P['sv_max']))
    k1 = dyn(s, a, sv)
    k2 = dyn(s + dt / 2 * k1, a, sv)
    k3 = dyn(s + dt / 2 * k2, a, sv)
    k4 = dyn(s + dt * k3, a, sv)
    s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s[2] = float(np.clip(s[2], P['s_min'], P['s_max']))
    return s


def collided(mp, s):
    x, y, psi = s[0], s[1], s[4]
    c, si = math.cos(psi), math.sin(psi)
    pts = []
    for lx in np.linspace(-P['length'] / 2, P['length'] / 2, 5):
        for ly in (-P['width'] / 2, 0.0, P['width'] / 2):
            pts.append((x + lx * c - ly * si, y + lx * si + ly * c))
    pts = np.array(pts)
    return bool(np.any(mp.dist(pts[:, 0], pts[:, 1]) < mp.res))


def run(laps=10, map_name='Zandvoort_map', latency=2, params=None, verbose=True,
        max_time=None, start=(0.0, 0.0, 1.195)):
    mp = Map(os.path.join(BASE_DIR, 'src', 'f1tenth_gym_ros', 'maps', map_name + '.yaml'))
    ctrl = FollowTheGap(**(params or {}))
    s = np.array([start[0], start[1], 0.0, 0.0, start[2], 0.0, 0.0])
    ch, sh = math.cos(start[2]), math.sin(start[2])
    n, fov = 1080, 4.7
    a_min, a_inc = -fov / 2, fov / (n - 1)
    queue = [(0.0, 0.0)] * latency
    t, dt = 0.0, 0.01
    lap_t0, dist, prev_proj = 0.0, 0.0, 0.0
    lap_times = []
    max_time = max_time or laps * 120.0
    while t < max_time:
        ranges = mp.scan(s[0], s[1], s[4], n, fov)
        queue.append(ctrl.compute(ranges, a_min, a_inc))
        steer, speed = queue.pop(0)
        px, py = s[0], s[1]
        s = step(s, speed, steer, dt)
        t += dt
        dist += math.hypot(s[0] - px, s[1] - py)
        if collided(mp, s):
            if verbose:
                print(f"💥 COLLISION at t={t:.2f}s lap {len(lap_times) + 1} pos=({s[0]:.1f},{s[1]:.1f})")
            return lap_times, False
        proj = (s[0] - start[0]) * ch + (s[1] - start[1]) * sh
        lat = abs(-(s[0] - start[0]) * sh + (s[1] - start[1]) * ch)
        if prev_proj < 0.0 <= proj and lat < 4.0 and dist > 200.0:
            lap_times.append(t - lap_t0)
            if verbose:
                print(f"🏁 Lap {len(lap_times):2d}: {lap_times[-1]:6.2f} s  ({dist:.0f} m)")
            lap_t0, dist = t, 0.0
            if len(lap_times) >= laps:
                return lap_times, True
        prev_proj = proj
    return lap_times, False


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--laps', type=int, default=10)
    ap.add_argument('--map', default='Zandvoort_map')
    ap.add_argument('--latency', type=int, default=2, help='control delay in 10 ms steps')
    a = ap.parse_args()
    t0 = time.time()
    lt, ok = run(a.laps, a.map, a.latency)
    print("=" * 50)
    print(f"Result: {'✅ ' + str(len(lt)) + ' clean laps' if ok else '❌ FAILED after ' + str(len(lt)) + ' laps'}")
    if lt:
        print(f"Best lap: {min(lt):.2f} s | Avg: {np.mean(lt):.2f} s | Total: {sum(lt):.2f} s")
    print(f"(wall time {time.time() - t0:.0f} s)")
