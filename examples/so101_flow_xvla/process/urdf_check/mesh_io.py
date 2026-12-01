"""
极简 mesh 读取 (STL / OBJ) 与基本几何体生成
==========================================================================

只依赖 numpy；不依赖 trimesh / open3d。
用于 urdf_viewer.py 显示 URDF 的 <visual> 外观。

支持：
    * 二进制 STL
    * ASCII STL
    * OBJ (v / f，三角化多边形，支持 v/vt/vn 和负索引)
    * box / cylinder / sphere 基本几何体

返回的 mesh 统一为 triangle soup 或索引形式：
    vertices: (V, 3) float64
    faces:    (F, 3) int
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np


def _triangulate(poly: list[int]) -> list[tuple[int, int, int]]:
    """扇形三角化多边形。"""
    if len(poly) < 3:
        return []
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def load_stl(path: Path) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    data = path.read_bytes()
    if not data:
        return None, None, "空文件"

    head = data[:60].decode("utf-8", errors="ignore")
    if head.startswith("version https://git-lfs"):
        return None, None, "Git LFS pointer (不是真实 STL，需要 git lfs pull)"

    # 二进制 STL: 84 + 50 * n
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        expected = 84 + 50 * n
        if n > 0 and expected == len(data):
            dtype = np.dtype([
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attr", "<u2"),
            ])
            arr = np.frombuffer(data[84:], dtype=dtype, count=n)
            vertices = arr["vertices"].reshape(-1, 3).astype(np.float64)
            faces = np.arange(3 * n, dtype=np.int64).reshape(n, 3)
            return vertices, faces, None

    # ASCII STL
    text = data.decode("utf-8", errors="ignore")
    if "facet" in text and "vertex" in text:
        pattern = re.compile(
            r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)")
        coords = pattern.findall(text)
        if coords and len(coords) % 3 == 0:
            vertices = np.array(coords, dtype=np.float64)
            faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
            return vertices, faces, None
        return None, None, "ASCII STL 解析失败"

    if head.lstrip().startswith("solid"):
        return None, None, "看起来是无效 STL (可能只有 solid 头)"
    return None, None, "不是可识别的 STL"


def load_obj(path: Path) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    vertices: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as e:  # noqa: BLE001
        return None, None, str(e)

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("f "):
            poly: list[int] = []
            for token in line.split()[1:]:
                idx_text = token.split("/")[0]
                if not idx_text:
                    continue
                idx = int(idx_text)
                # OBJ 负数索引: -1 表示最后一个顶点
                poly.append(idx - 1 if idx > 0 else len(vertices) + idx)
            faces.extend(_triangulate(poly))

    if not vertices or not faces:
        return None, None, "OBJ 没有有效顶点/面"
    return (np.array(vertices, dtype=np.float64),
            np.array(faces, dtype=np.int64), None)


def load_mesh(path: Path) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """按扩展名读取 STL/OBJ；失败返回 (None, None, error)。"""
    suffix = path.suffix.lower()
    if suffix == ".stl":
        return load_stl(path)
    if suffix == ".obj":
        return load_obj(path)
    return None, None, f"暂不支持 {suffix or '无扩展名'} (只支持 STL/OBJ)"


# ==========================================================================
# 网格简化
# ==========================================================================
def surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """三角面片总面积，用于按面积分配面数预算。"""
    if len(faces) == 0:
        return 0.0
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())


def decimate(vertices: np.ndarray, faces: np.ndarray,
             target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """顶点聚类简化：把空间上很近的顶点合并成一个，再丢掉退化三角形。

    和「隔几个面抽一个」不同，合并顶点不会在表面上均匀地挖出小洞，所以
    缩小后仍然是连续的实心外形；代价是细节变钝 (螺丝孔之类会糊掉)。

    做法：以包围盒对角线的 1/cells 为格子边长，落在同一格子的顶点取平均。
    STL 是三角面片汤 (同一顶点在每个三角形里各存一份)，合并后正好把共享
    边重新焊起来，因此相邻三角形的边界依然严丝合缝。

    cells 先用「表面积 / 格子面积 ≈ 面数」估算，再按实际结果迭代校正
    (面数约与 cells² 成正比)，通常 2~3 次就收敛，比二分查找快得多。
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if target_faces <= 0 or len(faces) <= target_faces or len(vertices) < 4:
        return vertices, faces

    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if diag <= 0.0:
        return vertices, faces

    # 用一维整数键代替 np.unique(axis=0)：顶点数上百万时快很多
    def cluster(cells: int) -> tuple[np.ndarray, np.ndarray]:
        cell = max(diag / cells, 1e-12)
        k = np.floor((vertices - lo) / cell).astype(np.int64)
        k -= k.min(axis=0)
        stride = int(k.max()) + 1
        if stride <= 1:
            return np.zeros((1, 3)), np.zeros((0, 3), dtype=np.int64)
        flat = (k[:, 0] * stride + k[:, 1]) * stride + k[:, 2]
        _, inverse = np.unique(flat, return_inverse=True)
        n = int(inverse.max()) + 1
        counts = np.bincount(inverse, minlength=n).astype(np.float64)
        merged = np.empty((n, 3), dtype=np.float64)
        for axis in range(3):
            merged[:, axis] = np.bincount(
                inverse, weights=vertices[:, axis], minlength=n) / counts
        new_faces = inverse[faces]
        keep = ((new_faces[:, 0] != new_faces[:, 1])
                & (new_faces[:, 1] != new_faces[:, 2])
                & (new_faces[:, 0] != new_faces[:, 2]))
        return merged, new_faces[keep]

    # 初值：格子面积 diag²/cells² 铺满表面积 area => 面数 ≈ area * cells² / diag²
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
    cells = 1
    if area > 0.0:
        cells = int(round(math.sqrt(target_faces * diag * diag / area)))
    cells = max(1, min(cells, 1024))

    best_v, best_f = vertices, faces
    best_err = abs(len(faces) - target_faces)
    for _ in range(6):
        merged, new_faces = cluster(cells)
        if len(new_faces) == 0:
            # 格子大到把所有顶点并成一个点，面全退化了；这种结果不能采用，
            # 否则预算很小时整个零件会直接消失。细化后再试，最好退回原网格。
            if cells <= 1:
                break
            cells = max(1, cells // 2)
            continue
        err = abs(len(new_faces) - target_faces)
        if err < best_err:
            best_v, best_f, best_err = merged, new_faces, err
        ratio = target_faces / float(len(new_faces))
        if 0.9 <= ratio <= 1.1:
            break
        next_cells = max(1, min(int(round(cells * math.sqrt(ratio))), 1024))
        if next_cells == cells:
            next_cells = max(1, min(cells + (1 if ratio > 1.0 else -1), 1024))
        cells = next_cells
    return best_v, best_f


# ==========================================================================
# 基本几何体
# ==========================================================================
def make_box(size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sx, sy, sz = (float(v) for v in size)
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    vertices = np.array([
        [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
        [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],   # bottom
        [4, 5, 6], [4, 6, 7],   # top
        [0, 1, 5], [0, 5, 4],   # front
        [2, 3, 7], [2, 7, 6],   # back
        [3, 0, 4], [3, 4, 7],   # left
        [1, 2, 6], [1, 6, 5],   # right
    ], dtype=np.int64)
    return vertices, faces


def make_cylinder(radius: float, length: float, segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1) * float(radius)
    z0, z1 = -float(length) / 2.0, +float(length) / 2.0
    bottom = np.column_stack([ring, np.full(segments, z0)])
    top = np.column_stack([ring, np.full(segments, z1)])
    vertices = np.vstack([bottom, top, [[0.0, 0.0, z0], [0.0, 0.0, z1]]])
    cb, ct = 2 * segments, 2 * segments + 1
    faces: list[list[int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, segments + j])
        faces.append([i, segments + j, segments + i])
        faces.append([cb, j, i])
        faces.append([ct, segments + i, segments + j])
    return vertices, np.array(faces, dtype=np.int64)


def make_sphere(radius: float, rings: int = 8, segments: int = 12) -> tuple[np.ndarray, np.ndarray]:
    pts: list[list[float]] = []
    for r in range(rings + 1):
        phi = -math.pi / 2.0 + math.pi * r / rings
        for s in range(segments):
            theta = 2.0 * math.pi * s / segments
            pts.append([
                radius * math.cos(phi) * math.cos(theta),
                radius * math.cos(phi) * math.sin(theta),
                radius * math.sin(phi),
            ])
    faces: list[list[int]] = []
    for r in range(rings):
        for s in range(segments):
            a = r * segments + s
            b = r * segments + (s + 1) % segments
            c = (r + 1) * segments + (s + 1) % segments
            d = (r + 1) * segments + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.array(pts, dtype=np.float64), np.array(faces, dtype=np.int64)
