#!/usr/bin/env python3
"""干渉計算用の簡略メッシュ（meshes/collision/*.stl）を、表示用のメッシュ（meshes/*.dae）から作る。

各リンクを平面で数個に切り分け、それぞれを包む凸多面体（面の向きを絞ったもの）に置き換える。
凸多面体は必ず元の形を含む（干渉の見落としは増えない。外側に少し太る）。

使い方: pip install numpy scipy trimesh pycollada && python3 scripts/make_collision_meshes.py
"""
import pathlib

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, HalfspaceIntersection

MESHES = pathlib.Path(__file__).resolve().parent.parent / 'meshes'
PIECES = {'crawler': 5, 'body': 8, 'boom': 6, 'arm': 5, 'bucket': 4}   # 切り分ける数
PLANES = 26       # 凸多面体 1 個の面の向きの数（6 は軸方向）
MARGIN = 0.001    # 外側への余裕 [m]


def clip(tri, axis, d, sign):
    """三角形の集まりを平面で切り、sign 側だけを残した点群の三角形を返す。"""
    out = []
    s = (tri[:, :, axis] - d) * sign
    out.append(tri[(s >= 0).all(1)])
    for t, v in zip(tri[(s > 0).any(1) & (s < 0).any(1)], s[(s > 0).any(1) & (s < 0).any(1)]):
        poly = []
        for i in range(3):
            j = (i + 1) % 3
            if v[i] >= 0:
                poly.append(t[i])
            if v[i] * v[j] < 0:
                poly.append(t[i] + (t[j] - t[i]) * v[i] / (v[i] - v[j]))
        for k in range(1, len(poly) - 1):
            out.append(np.array([[poly[0], poly[k], poly[k + 1]]]))
    return np.concatenate(out)


def volume(tri):
    try:
        return ConvexHull(tri.reshape(-1, 3)).volume
    except Exception:   # 平らな部分
        return 0.0


def best_cut(tri):
    p = tri.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    v0, best = volume(tri), (0.0, None)
    for axis in range(3):
        for f in np.linspace(.1, .9, 17):
            d = lo[axis] + (hi[axis] - lo[axis]) * f
            a, b = clip(tri, axis, d, 1), clip(tri, axis, d, -1)
            if len(a) and len(b):
                gain = v0 - volume(a) - volume(b)
                if gain > best[0]:
                    best = (gain, (a, b))
    return best


def wrap(tri):
    """点群を含む凸多面体。凸包の面の向きから、体積が最も減るものを順に選ぶ。"""
    p = tri.reshape(-1, 3)
    hull = ConvexHull(p)
    p = p[hull.vertices]
    centre = p.mean(0)
    cand = np.unique(hull.equations[:, :3].round(3), axis=0)
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)
    normals = np.vstack([np.eye(3), -np.eye(3)])

    def solid(n):
        h = np.hstack([n, -((p @ n.T).max(0) + MARGIN)[:, None]])
        return HalfspaceIntersection(h, centre).intersections

    corners = solid(normals)
    while len(normals) < PLANES:
        over = (corners @ cand.T).max(0) - (p @ cand.T).max(0)   # その向きで太っている量
        k = over.argmax()
        if over[k] < 0.01:
            break
        normals = np.vstack([normals, cand[k]])
        corners = solid(normals)
    return trimesh.convex.convex_hull(corners)


def main():
    (MESHES / 'collision').mkdir(exist_ok=True)
    for name, n in PIECES.items():
        src = trimesh.load(MESHES / f'zx200-{name}.dae').to_geometry()
        parts = [np.asarray(src.triangles)]
        cuts = [best_cut(parts[0])]
        while len(parts) < n:
            i = max(range(len(parts)), key=lambda k: cuts[k][0])
            if cuts[i][1] is None:
                break
            a, b = cuts[i][1]
            parts[i:i + 1] = [a, b]
            cuts[i:i + 1] = [best_cut(a), best_cut(b)]
        solids = [wrap(t) for t in parts]
        for t, s in zip(parts, solids):   # 元の形が必ず中に入っていること
            d = t.reshape(-1, 3) @ s.face_normals.T - (s.triangles[:, 0] * s.face_normals).sum(1)
            assert d.max() < 1e-6, (name, d.max())
        out = trimesh.util.concatenate(solids)
        out.export(MESHES / 'collision' / f'zx200-{name}.stl')
        print(f'{name}: {len(src.faces)} -> {len(out.faces)} faces, {len(solids)} pieces, '
              f'volume of hulls {sum(volume(t) for t in parts):.2f} -> {sum(s.volume for s in solids):.2f} m3')


if __name__ == '__main__':
    main()
