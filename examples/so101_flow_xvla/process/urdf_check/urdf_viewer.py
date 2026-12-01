"""
URDF 骨架查看器 (零第三方 GUI 依赖)
==========================================================================

功能
----
* 解析任意 URDF 的 link/joint 树；
* 每个可动关节一个滑条，拖动时 3D 骨架/外观实时更新；
* 鼠标左键拖动旋转视角，滚轮缩放；
* 下拉选择两个关节点 (base / 任意关节 / ee)，实时显示两点距离 (mm / m)；
* 可加载 urdf_probe.py 保存的位姿 JSON，直接查看实机姿态对应的 URDF 姿态；
* **默认开启外观显示**：读取 URDF <visual> 的 mesh/box/cylinder/sphere，
  按 <origin> 和材质颜色绘制；mesh 缺失/是 Git LFS pointer 时自动回退到骨架。

依赖
----
    Python 3 + tkinter (标准库) + numpy
    不需要 matplotlib / placo / pybullet / trimesh。

注意
----
* 外观优先使用 URDF 同目录下的 mesh；也可用 --assets-dir 指定资源目录。
* 外观三角面按 --mesh-max-faces 做预算简化 (顶点聚类，不会在表面挖出小洞)；
  另外自动生成一份低模，拖动/缩放时用低模渲染，停手后 0.2 秒再画全模。
* 首次显示 / 改窗口大小时自动缩放居中，模型尽量填满画布 (手动滚轮缩放后
  就不再自动适配)。
* 骨架线段长度 = 相邻关节原点距离，正好和实物上“两个关节轴之间的距离”对比。
* URDF 单位: 米 / 弧度；滑条上显示的是度 (旋转关节) 或米 (移动关节)。

用法
----
    # 默认读取 config/so101_check.yaml，默认显示外观
    python urdf_viewer.py

    # 直接指定 URDF 和末端 link
    python urdf_viewer.py --urdf path/to/robot.urdf --ee-link gripper_frame_link

    # 关闭外观，只看骨架
    python urdf_viewer.py --no-visual

    # mesh 在别的目录 / STL 是毫米
    python urdf_viewer.py --assets-dir path/to/assets --mesh-scale 0.001

    # 加载实机位姿 (由 urdf_probe.py pose --save 生成)
    python urdf_viewer.py --pose pose.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk

import mesh_io
from urdf_kin import MOVABLE_TYPES, UrdfModel

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "so101_check.yaml"


# ==========================================================================
# 配置
# ==========================================================================
def resolve_from_config(config_path: Path) -> tuple[Path, str | None, str | None]:
    """读取 YAML，返回 (urdf, base_link, end_effector_link)。"""
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base_dir = config_path.resolve().parent

    urdf = Path(str(raw["urdf"]))
    if not urdf.is_absolute():
        urdf = (base_dir / urdf).resolve()
    base_link = raw.get("base_link")
    ee_link = None

    chains = raw.get("chains") or []
    if chains:
        chain = chains[0]
        if chain.get("urdf"):
            p = Path(str(chain["urdf"]))
            urdf = p if p.is_absolute() else (base_dir / p).resolve()
        base_link = chain.get("base_link", base_link)
        ee_link = chain.get("end_effector_link")
    return urdf, base_link, ee_link


# ==========================================================================
# 查看器
# ==========================================================================
class UrdfViewer:
    def __init__(self, root: tk.Tk, model: UrdfModel, base_link: str | None,
                 ee_link: str, pose: dict | None = None,
                 show_visual: bool = True, assets_dir: str | None = None,
                 mesh_max_faces: int = 50000, mesh_scale: float = 1.0):
        self.root = root
        self.model = model
        self.base_link = base_link or model.root
        self.ee_link = ee_link

        # 默认侧前方俯视：机械臂长轴落在屏幕横向，配合自适应缩放能填满画布
        self.yaw = math.radians(90.0)
        self.pitch = math.radians(35.0)
        self.zoom = 900.0
        self._zoom_fitted = False
        self._user_zoomed = False
        self._last_mouse: tuple[int, int] | None = None
        self._interacting = False
        self._full_redraw_job = None
        self._pending_job = None

        self._visual_enabled = bool(show_visual)
        self.mesh_scale = float(mesh_scale)
        self.mesh_max_faces = max(200, int(mesh_max_faces))
        self._palette_cache: dict[tuple[float, float, float], list[str]] = {}
        self.mesh_visuals: list[dict] = []
        self.mesh_visuals_low: list[dict] = []
        if self._visual_enabled:
            self.mesh_visuals, self.mesh_visuals_low = self._load_visuals(
                Path(assets_dir) if assets_dir else None)

        self.sliders: dict[str, tuple[tk.DoubleVar, object, tuple[float, float]]] = {}
        self.point_names = ["base", "ee"] + [
            j.name for j in model.joints.values() if j.name not in ("base", "ee")
        ]
        self.center = self._compute_center()

        self._build_ui()
        if pose:
            self._apply_pose(pose)
        self.root.after(50, self.redraw)

    # ------------------------------------------------------------------
    # 外观 mesh
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_mesh(filename: str, urdf_dir: Path,
                      assets_dir: Path | None) -> Path | None:
        raw = str(filename)
        for prefix in ("package://", "file://"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):]
        p = Path(raw)
        candidates: list[Path] = []
        if p.is_absolute():
            candidates.append(p)
        else:
            # 显式 --assets-dir 优先，便于覆盖缺失/损坏的 URDF 同级 assets
            if assets_dir is not None:
                candidates.append(assets_dir / p)
                candidates.append(assets_dir / p.name)
            # 默认就在 URDF 自己所在目录里找（assets/xxx.stl 或同目录 xxx.stl）
            candidates.append(urdf_dir / p)
            candidates.append(urdf_dir / p.name)
        for c in candidates:
            if c.exists():
                return c
        # 相对路径布局和 URDF 不一致时 (如 meshes/ vs assets/)，递归搜 URDF 目录树
        roots = [urdf_dir]
        if assets_dir is not None:
            roots.insert(0, assets_dir)
        for root in roots:
            matches = sorted(root.rglob(p.name))
            if matches:
                return matches[0]
        return None

    def _low_budget(self) -> int:
        """交互时的低模面数预算。

        实测 1200x800 画布上每帧耗时约 = 面数 * 16us，3200 面约 50ms，
        拖动时手感够用；全模 50000 面要 0.8s，只在停手后画一次。
        低模与全模预算脱钩 (最多取全模的一半)，这样把全模调小时
        拖动并不会跟着变得特别粗糙；但不能超过全模预算。
        """
        return max(200, min(3200, self.mesh_max_faces // 2))

    def _load_visuals(self, assets_dir: Path | None
                      ) -> tuple[list[dict], list[dict]]:
        """读取 visual，返回 (全模列表, 低模列表)；两份只是三角面数不同。"""
        t0 = time.perf_counter()
        urdf_dir = self.model.path.parent
        loaded: list[dict] = []
        missing: list[str] = []
        cache: dict[Path, tuple] = {}   # 同一个 STL 可能被多个 link 引用

        for visual in self.model.visuals:
            simplify = visual.kind == "mesh"
            if simplify:
                path = self._resolve_mesh(visual.filename or "", urdf_dir, assets_dir)
                if path is None:
                    missing.append(
                        f"{visual.filename}: 文件不存在 "
                        f"(已查 {assets_dir or urdf_dir})")
                    continue
                if path not in cache:
                    cache[path] = mesh_io.load_mesh(path)
                vertices, faces, error = cache[path]
                if error or vertices is None or faces is None:
                    # 打印完整路径，方便区分「没找到」和「找到了但内容无效」
                    missing.append(f"{path}: {error}")
                    continue
            elif visual.kind == "box" and visual.size is not None:
                vertices, faces = mesh_io.make_box(visual.size)
            elif visual.kind == "cylinder":
                vertices, faces = mesh_io.make_cylinder(
                    visual.radius or 0.02, visual.length or 0.05)
            elif visual.kind == "sphere":
                vertices, faces = mesh_io.make_sphere(visual.radius or 0.02)
            else:
                continue

            T = visual.origin_transform
            vertices = (np.asarray(vertices, dtype=np.float64)
                        * (visual.scale * self.mesh_scale))
            vertices = vertices @ T[:3, :3].T + T[:3, 3]
            color = np.array(visual.color[:3] if visual.color else (0.72, 0.76, 0.82),
                             dtype=np.float64)
            loaded.append({
                "link": visual.link,
                "vertices": vertices,
                "faces": np.asarray(faces, dtype=np.int64),
                "color": color,
                "simplify": simplify,
            })

        raw_faces = sum(len(item["faces"]) for item in loaded)

        # 按表面积分配预算：整个模型上三角面大小接近，小组件不会被压成方块
        areas = [mesh_io.surface_area(item["vertices"], item["faces"])
                 for item in loaded]

        def allocate(budget: int) -> list[int]:
            total = sum(a for item, a in zip(loaded, areas) if item["simplify"])
            out: list[int] = []
            for item, area in zip(loaded, areas):
                n = len(item["faces"])
                if not item["simplify"] or total <= 0.0:
                    out.append(n)
                    continue
                target = round(budget * area / total)
                out.append(max(16, min(n, target)))
            return out

        full_targets = allocate(self.mesh_max_faces)
        low_targets = allocate(self._low_budget())

        full: list[dict] = []
        low: list[dict] = []
        for item, n_full, n_low in zip(loaded, full_targets, low_targets):
            if not item["simplify"]:
                # box/cylinder/sphere 本身很小，简化只会把它弄坏
                full.append(item)
                low.append(item)
                continue
            v_full, f_full = mesh_io.decimate(item["vertices"], item["faces"], n_full)
            v_low, f_low = mesh_io.decimate(item["vertices"], item["faces"], n_low)
            full.append({**item, "vertices": v_full, "faces": f_full})
            low.append({**item, "vertices": v_low, "faces": f_low})

        mesh_faces = sum(len(item["faces"]) for item in loaded if item["simplify"])
        ratio_full = min(1.0, self.mesh_max_faces / mesh_faces) if mesh_faces else 1.0

        full_faces = sum(len(item["faces"]) for item in full)
        low_faces = sum(len(item["faces"]) for item in low)
        simplified = "" if ratio_full >= 1.0 else f", 简化到 {ratio_full:.0%}"
        print(f"[外观] visual={len(self.model.visuals)}, 已加载={len(loaded)}, "
              f"缺失/无效={len(missing)}, 三角形={full_faces} "
              f"(原始 {raw_faces}{simplified}), 低模={low_faces}, "
              f"加载+简化 {(time.perf_counter() - t0) * 1000:.0f} ms")
        for msg in missing[:12]:
            print(f"  [跳过] {msg}")
        if len(missing) > 12:
            print(f"  ... 还有 {len(missing) - 12} 个")
        if any("Git LFS pointer" in msg for msg in missing):
            print("  [提示] 上面这些 mesh 文件能找到，但内容只是 Git LFS pointer"
                  " (约 135 字节)；需要在有 .git 的仓库里 git lfs pull，"
                  "或换成真实 STL")
        if not loaded:
            print("  [提示] 未找到可用 mesh/primitive，viewer 只显示骨架")
        return full, low

    # ------------------------------------------------------------------
    def _compute_center(self) -> np.ndarray:
        """视角中心：有外观时用 mesh 包围盒中心，否则用关节点均值。

        只按关节点求均值时，mesh 往往偏向一侧 (底座附近关节点密)，
        默认视角就会出现一半空白、末端被裁掉的情况。
        """
        transforms = self.model.fk({})
        points = [np.zeros(3)]
        points.extend(self.model.joint_origins(transforms).values())
        if self.ee_link in transforms:
            points.append(transforms[self.ee_link][:3, 3])
        center = np.mean(np.array(points), axis=0)

        lo = hi = None
        for item in self.mesh_visuals:
            T = transforms.get(item["link"])
            if T is None or len(item["vertices"]) == 0:
                continue
            V = item["vertices"] @ T[:3, :3].T + T[:3, 3]
            item_lo, item_hi = V.min(axis=0), V.max(axis=0)
            lo = item_lo if lo is None else np.minimum(lo, item_lo)
            hi = item_hi if hi is None else np.maximum(hi, item_hi)
        if lo is not None and hi is not None:
            center = 0.5 * (lo + hi)
        return center

    def _slider_spec(self, joint) -> tuple[float, float, float, str]:
        """返回 (min, max, resolution, unit)。旋转用度，移动用米。"""
        if joint.type in ("revolute", "continuous"):
            if joint.type != "continuous" and joint.lower is not None and joint.upper is not None:
                return (math.degrees(joint.lower), math.degrees(joint.upper), 0.5, "deg")
            return (-180.0, 180.0, 0.5, "deg")
        if joint.type == "prismatic":
            if joint.lower is not None and joint.upper is not None:
                return (joint.lower, joint.upper, 0.001, "m")
            return (-0.2, 0.2, 0.001, "m")
        return (0.0, 0.0, 0.1, "")

    def _build_ui(self) -> None:
        self.root.title(f"URDF Viewer - {self.model.path.name}  (ee={self.ee_link})")
        self.root.geometry("1280x820")

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, width=340)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        right = ttk.Frame(main)
        right.pack(side="right", fill="both", expand=True)

        # 左侧可滚动面板
        panel_canvas = tk.Canvas(left, width=320, highlightthickness=0)
        scroll = ttk.Scrollbar(left, orient="vertical", command=panel_canvas.yview)
        panel_canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        panel_canvas.pack(side="left", fill="both", expand=True)

        inner = ttk.Frame(panel_canvas)
        window_id = panel_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda e: panel_canvas.configure(scrollregion=panel_canvas.bbox("all")),
        )
        panel_canvas.bind(
            "<Configure>",
            lambda e: panel_canvas.itemconfigure(window_id, width=e.width),
        )

        ttk.Label(inner, text="关节", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=8, pady=(8, 2))
        ttk.Label(inner, text="拖动滑条改变 URDF 姿态", foreground="#64748b").pack(
            anchor="w", padx=8, pady=(0, 6))

        if not self._visual_enabled:
            ttk.Label(inner, text="外观已关闭 (--no-visual)",
                      foreground="#94a3b8").pack(anchor="w", padx=8, pady=(0, 6))
        elif self.mesh_visuals:
            n_full = sum(len(v["faces"]) for v in self.mesh_visuals)
            n_low = sum(len(v["faces"]) for v in self.mesh_visuals_low)
            self.show_visual_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(
                inner, text=f"显示外观 ({n_full} 面 / 拖动时 {n_low} 面)",
                variable=self.show_visual_var, command=self.redraw,
            ).pack(anchor="w", padx=8, pady=(0, 6))
        else:
            ttk.Label(inner, text="未找到可用 visual mesh，仅显示骨架",
                      foreground="#94a3b8").pack(anchor="w", padx=8, pady=(0, 6))

        for joint in self.model.joints.values():
            if joint.type not in MOVABLE_TYPES:
                continue
            lo, hi, res, unit = self._slider_spec(joint)
            initial = min(max(0.0, lo), hi)
            var = tk.DoubleVar(value=initial)
            row = ttk.Frame(inner)
            row.pack(fill="x", padx=8, pady=2)
            ttk.Label(row, text=f"{joint.name}  ({unit})", width=24).pack(anchor="w")
            scale = tk.Scale(
                row, from_=lo, to=hi, resolution=res, orient="horizontal",
                variable=var, command=self._on_slider, length=285,
                showvalue=True, digits=3,
            )
            scale.pack(fill="x")
            # 松开滑条立刻补画全模，不用等防抖
            scale.bind("<ButtonRelease-1>", lambda _e: self._end_interaction())
            self.sliders[joint.name] = (var, joint, (lo, hi))

        buttons = ttk.Frame(inner)
        buttons.pack(fill="x", padx=8, pady=8)
        ttk.Button(buttons, text="全部归零", command=self.zero_all).pack(side="left")
        ttk.Button(buttons, text="打印关节值", command=self.print_joints).pack(
            side="left", padx=6)
        ttk.Button(buttons, text="打印连杆长度", command=self.print_links).pack(
            side="left")

        ttk.Separator(inner).pack(fill="x", padx=8, pady=8)

        ttk.Label(inner, text="点对点距离", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=8)
        meas = ttk.Frame(inner)
        meas.pack(fill="x", padx=8, pady=4)
        self.a_var = tk.StringVar(value="base")
        self.b_var = tk.StringVar(value="ee")
        a_box = ttk.Combobox(meas, textvariable=self.a_var, values=self.point_names,
                             state="readonly", width=14)
        a_box.pack(side="left")
        ttk.Label(meas, text=" <-> ").pack(side="left")
        b_box = ttk.Combobox(meas, textvariable=self.b_var, values=self.point_names,
                             state="readonly", width=14)
        b_box.pack(side="left")
        a_box.bind("<<ComboboxSelected>>", lambda _e: self.redraw())
        b_box.bind("<<ComboboxSelected>>", lambda _e: self.redraw())

        self.dist_label = ttk.Label(inner, text="--", font=("Consolas", 11, "bold"))
        self.dist_label.pack(anchor="w", padx=8, pady=(4, 8))

        ttk.Label(inner, text="当前关节值 (可复制)", foreground="#64748b").pack(
            anchor="w", padx=8)
        self.info = tk.Text(inner, height=8, width=38, wrap="word",
                            font=("Consolas", 9), borderwidth=1, relief="solid")
        self.info.pack(fill="x", padx=8, pady=(2, 10))

        # 右侧 3D 画布
        self.canvas = tk.Canvas(right, bg="#f7f7f8", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: self._end_interaction())
        self.canvas.bind("<MouseWheel>", self._on_wheel)          # Windows / macOS
        self.canvas.bind("<Button-4>", lambda e: self._zoom(1.1))  # Linux
        self.canvas.bind("<Button-5>", lambda e: self._zoom(1 / 1.1))
        self.canvas.focus_set()

    # ------------------------------------------------------------------
    # 数据 / 交互
    # ------------------------------------------------------------------
    def _collect_q(self) -> dict[str, float]:
        q: dict[str, float] = {}
        for name, (var, joint, _range) in self.sliders.items():
            value = float(var.get())
            q[name] = value if joint.type == "prismatic" else math.radians(value)
        return q

    def _schedule_redraw(self) -> None:
        """把连续的拖动事件合并成 16ms 一次，避免重绘排队越拖越卡。"""
        if self._pending_job is not None:
            return
        self._pending_job = self.root.after(16, self._run_scheduled_redraw)

    def _run_scheduled_redraw(self) -> None:
        self._pending_job = None
        self.redraw()

    def _interact_redraw(self, delay_ms: int = 180) -> None:
        """交互中：先画低模，停手 delay_ms 后再画全模。"""
        self._interacting = True
        self._schedule_redraw()
        if self._full_redraw_job is not None:
            self.root.after_cancel(self._full_redraw_job)
        self._full_redraw_job = self.root.after(delay_ms, self._end_interaction)

    def _on_canvas_resize(self, event) -> None:
        """窗口缩放：先用低模跟手，停手后再补一次全模。"""
        size = (event.width, event.height)
        if size == getattr(self, "_canvas_size", None):
            return
        self._canvas_size = size
        # 用户还没自己缩放过时，跟着画布尺寸重新适配，避免放大窗口后一片空白
        if not self._user_zoomed:
            self._zoom_fitted = False
        # 拉窗口时两次 Configure 之间常有短暂停顿，防抖放宽一点，
        # 免得停顿 180ms 就触发 0.8s 的全模重绘，拖窗口反而更卡
        self._interact_redraw(delay_ms=400)

    def _on_slider(self, _value) -> None:
        self._interact_redraw()

    def _end_interaction(self) -> None:
        self._interacting = False
        self._full_redraw_job = None
        self.redraw()

    def _reset_interaction(self) -> None:
        self._interacting = False
        for job in ("_full_redraw_job", "_pending_job"):
            handle = getattr(self, job)
            if handle is not None:
                try:
                    self.root.after_cancel(handle)
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, job, None)

    def _apply_pose(self, pose: dict) -> None:
        q = pose.get("joints_rad") or {}
        for name, value in q.items():
            item = self.sliders.get(name)
            if item is None:
                continue
            var, joint, (lo, hi) = item
            shown = value if joint.type == "prismatic" else math.degrees(value)
            var.set(min(max(float(shown), lo), hi))
        self._reset_interaction()

    def zero_all(self) -> None:
        for name, (var, joint, (lo, hi)) in self.sliders.items():
            var.set(min(max(0.0, lo), hi))
        self._reset_interaction()
        self.redraw()

    def print_joints(self) -> None:
        q = self._collect_q()
        lines = []
        for name, (var, joint, _range) in self.sliders.items():
            if joint.type == "prismatic":
                lines.append(f"{name:<20} {float(var.get()):+.4f} m")
            else:
                lines.append(f"{name:<20} {float(var.get()):+.2f} deg  ({q[name]:+.4f} rad)")
        lines.append("")
        lines.append("joints_rad = " + json.dumps(
            {k: round(v, 6) for k, v in q.items()}, ensure_ascii=False))
        text = "\n".join(lines)
        print(text)
        self.info.delete("1.0", "end")
        self.info.insert("end", text)

    def print_links(self) -> None:
        """打印 base -> ee 链上相邻关节原点的距离，便于和实物尺子测量对比。"""
        q = self._collect_q()
        chain = self.model.chain_joints(self.ee_link, self.base_link)
        lengths = self.model.link_lengths(q, chain, self.base_link)
        lines = ["base -> ee 链上相邻关节点距离 (米):"]
        for item in lengths:
            lines.append(
                f"  {item['from']:<20} -> {item['to']:<20} {item['length_m']:.4f} m "
                f"({item['length_m'] * 1000:.1f} mm)")
        text = "\n".join(lines)
        print(text)
        self.info.delete("1.0", "end")
        self.info.insert("end", text)

    def _on_press(self, event) -> None:
        self._last_mouse = (event.x, event.y)
        self._interacting = True

    def _on_drag(self, event) -> None:
        if self._last_mouse is None:
            return
        dx = event.x - self._last_mouse[0]
        dy = event.y - self._last_mouse[1]
        self._last_mouse = (event.x, event.y)
        self.yaw += dx * 0.008
        self.pitch = float(np.clip(self.pitch + dy * 0.008,
                                   -math.radians(89), math.radians(89)))
        self._interact_redraw()

    def _on_wheel(self, event) -> None:
        self._zoom(1.1 if event.delta > 0 else 1 / 1.1)

    def _zoom(self, factor: float) -> None:
        # 用户手动缩放后就不再自动适配了
        self._user_zoomed = True
        self.zoom = float(np.clip(self.zoom * factor, 100.0, 5000.0))
        self._interact_redraw()

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def _camera_rotation(self) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        return Ry @ Rx

    def _fit_zoom(self, transforms: dict[str, np.ndarray],
                  origins: dict[str, np.ndarray], w: float, h: float) -> None:
        """首次显示时按当前视角把模型缩放/平移到画布中央。

        固定 zoom 在模型大小或窗口尺寸变化时会出现大量空白 (或末端被裁)，
        所以第一次拿到真实画布尺寸后，用所有 mesh 顶点 + 关节点的投影范围
        反算 zoom，四周留 8% 边距。
        """
        pts = [np.zeros(3)]
        pts.extend(origins.values())
        for item in self.mesh_visuals:
            T = transforms.get(item["link"])
            if T is None or len(item["vertices"]) == 0:
                continue
            pts.append(item["vertices"] @ T[:3, :3].T + T[:3, 3])
        P = np.concatenate([np.atleast_2d(p) for p in pts])
        R = self._camera_rotation()
        pc = (R @ (P - self.center).T).T
        span_x = max(float(np.ptp(pc[:, 0])), 1e-6)
        span_y = max(float(np.ptp(pc[:, 1])), 1e-6)
        # 3D 包围盒中心投影后不一定是投影包围盒中心，补一个小平移，四边留白对称
        half = 0.5 * (pc[:, :2].max(axis=0) + pc[:, :2].min(axis=0))
        self.center = self.center + R.T @ np.array([half[0], half[1], 0.0])
        zoom = 0.92 * min(w / span_x, h / span_y)
        self.zoom = float(np.clip(zoom, 100.0, 5000.0))

    def redraw(self) -> None:
        # 直接重绘时取消已排队的节流任务，避免同一帧画两次
        if self._pending_job is not None:
            try:
                self.root.after_cancel(self._pending_job)
            except Exception:  # noqa: BLE001
                pass
            self._pending_job = None
        w = max(self.canvas.winfo_width(), 2)
        h = max(self.canvas.winfo_height(), 2)
        self.canvas.delete("all")

        q = self._collect_q()
        transforms = self.model.fk(q)
        origins = self.model.joint_origins(transforms)
        segments = self.model.segments(transforms)

        # 第一次拿到真实画布尺寸后自适应缩放，避免模型只占画布一小块
        if not self._zoom_fitted and w > 100 and h > 100:
            self._fit_zoom(transforms, origins, w, h)
            self._zoom_fitted = True

        base_point = transforms.get(self.base_link, np.eye(4))[:3, 3]
        ee_point = transforms.get(self.ee_link, np.eye(4))[:3, 3]
        points: dict[str, np.ndarray] = {"base": base_point, "ee": ee_point, **origins}

        R = self._camera_rotation()
        cx, cy = w * 0.5, h * 0.5
        center = self.center

        def project(p: np.ndarray) -> tuple[float, float, float]:
            pc = R @ (p - center)
            return cx + self.zoom * pc[0], cy - self.zoom * pc[1], float(pc[2])

        # 地面网格 (z=0)
        for i in range(-4, 5):
            v = i * 0.1
            for p1, p2 in (
                (np.array([v, -0.4, 0.0]), np.array([v, 0.4, 0.0])),
                (np.array([-0.4, v, 0.0]), np.array([0.4, v, 0.0])),
            ):
                x1, y1, _ = project(p1)
                x2, y2, _ = project(p2)
                self.canvas.create_line(x1, y1, x2, y2, fill="#e5e7eb", width=1)

        # 外观 mesh (先画，骨架/关节点覆盖在上面)
        show_var = getattr(self, "show_visual_var", None)
        if self.mesh_visuals and show_var is not None and show_var.get():
            self._draw_meshes(transforms, R, cx, cy, center,
                              low=self._interacting)

        # 世界坐标轴 (base)
        bx, by, _ = project(base_point)
        for vec, color in (
            (np.array([0.08, 0.0, 0.0]), "#ef4444"),
            (np.array([0.0, 0.08, 0.0]), "#22c55e"),
            (np.array([0.0, 0.0, 0.08]), "#3b82f6"),
        ):
            x2, y2, _ = project(base_point + vec)
            self.canvas.create_line(bx, by, x2, y2, fill=color, width=2)

        # 骨架线段 (远到近)
        draw_segments = []
        for seg in segments:
            x1, y1, d1 = project(seg["start"])
            x2, y2, d2 = project(seg["end"])
            draw_segments.append((0.5 * (d1 + d2), x1, y1, x2, y2))
        for _d, x1, y1, x2, y2 in sorted(draw_segments, key=lambda t: t[0]):
            self.canvas.create_line(x1, y1, x2, y2, fill="#334155",
                                    width=3, capstyle="round")

        # 关节点
        for joint in self.model.joints.values():
            p = origins.get(joint.name)
            if p is None:
                continue
            x, y, _ = project(p)
            color = "#2563eb" if joint.type in MOVABLE_TYPES else "#64748b"
            r = 5 if joint.type in MOVABLE_TYPES else 3
            self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                    fill=color, outline="white")
            self.canvas.create_text(x + 7, y - 7, text=joint.name, anchor="w",
                                    fill="#475569", font=("Segoe UI", 8))

        # base / ee
        self.canvas.create_rectangle(bx - 5, by - 5, bx + 5, by + 5,
                                     fill="#111827", outline="white")
        ex, ey, _ = project(ee_point)
        self.canvas.create_oval(ex - 7, ey - 7, ex + 7, ey + 7,
                                fill="#f97316", outline="white")
        self.canvas.create_text(ex + 9, ey + 9, text="ee", anchor="w",
                                fill="#c2410c", font=("Segoe UI", 9, "bold"))

        # ee 坐标轴
        T = transforms.get(self.ee_link, np.eye(4))
        for i, color in enumerate(("#ef4444", "#22c55e", "#3b82f6")):
            p2 = ee_point + T[:3, i] * 0.05
            x2, y2, _ = project(p2)
            self.canvas.create_line(ex, ey, x2, y2, fill=color, width=2)

        # 距离测量
        name_a, name_b = self.a_var.get(), self.b_var.get()
        pa, pb = points.get(name_a), points.get(name_b)
        if pa is not None and pb is not None:
            dist = float(np.linalg.norm(pa - pb))
            ax, ay, _ = project(pa)
            bx2, by2, _ = project(pb)
            self.canvas.create_line(ax, ay, bx2, by2, fill="#f97316",
                                    width=2, dash=(5, 4))
            for x, y in ((ax, ay), (bx2, by2)):
                self.canvas.create_oval(x - 8, y - 8, x + 8, y + 8,
                                        outline="#f97316", width=2)
            mx, my = 0.5 * (ax + bx2), 0.5 * (ay + by2)
            self.canvas.create_text(
                mx, my - 12, text=f"{dist * 1000:.1f} mm", fill="#c2410c",
                font=("Consolas", 10, "bold"))
            self.dist_label.config(text=f"{dist * 1000:.1f} mm   ({dist:.4f} m)")
        else:
            self.dist_label.config(text="--")

        # 左下角提示
        self.canvas.create_text(
            12, h - 12, anchor="sw",
            text="左键拖动旋转 | 滚轮缩放 | 左侧下拉选择两点测距",
            fill="#94a3b8", font=("Segoe UI", 9))

    SHADE_LEVELS = 24

    def _palette(self, color: np.ndarray) -> list[str]:
        """一种材质的 24 档明暗颜色字符串，只算一次。"""
        key = (float(color[0]), float(color[1]), float(color[2]))
        palette = self._palette_cache.get(key)
        if palette is None:
            levels = np.linspace(0.35, 1.0, self.SHADE_LEVELS)[:, None]
            rgb = np.clip(np.array(key)[None, :] * levels, 0.0, 1.0) * 255.0
            rgb = rgb.astype(np.int64)
            palette = ["#%02x%02x%02x" % (r, g, b) for r, g, b in rgb]
            self._palette_cache[key] = palette
        return palette

    def _draw_meshes(self, transforms: dict[str, np.ndarray], R: np.ndarray,
                     cx: float, cy: float, center: np.ndarray,
                     low: bool = False) -> int:
        """投影 + 平面着色 + 画家算法绘制 mesh 三角面，返回绘制的面数。

        low=True 时用低模 (交互中)，保证拖动/缩放跟手。
        为了速度：整帧只做一次 np.argsort 全局深度排序，颜色查缓存，
        多边形不带描边，亚像素三角形直接丢掉。
        """
        items = self.mesh_visuals_low if low else self.mesh_visuals
        if not items:
            return 0

        light = np.array([0.35, -0.55, 0.75], dtype=np.float64)
        light /= np.linalg.norm(light)
        top = self.SHADE_LEVELS - 1

        coords_parts: list[np.ndarray] = []
        level_parts: list[np.ndarray] = []
        color_parts: list[list[str]] = []
        depth_parts: list[np.ndarray] = []

        for item in items:
            T = transforms.get(item["link"])
            F = item["faces"]
            if T is None or len(F) == 0:
                continue
            V = item["vertices"] @ T[:3, :3].T + T[:3, 3]
            pc = (R @ (V - center).T).T
            x = cx + self.zoom * pc[:, 0]
            y = cy - self.zoom * pc[:, 1]
            z = pc[:, 2]

            v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            n = np.cross(v1 - v0, v2 - v0)
            norm = np.sqrt((n * n).sum(axis=1))
            ok = norm > 1e-12
            # 双面光照：法线方向可能因为 STL 绕序不一致而反了，取绝对值
            cos = np.zeros(len(F), dtype=np.float64)
            np.divide(np.abs(n @ light), norm, out=cos, where=ok)
            level = np.clip(cos * top + 0.5, 0, top).astype(np.int64)

            px, py = x[F], y[F]
            ok &= ((px.max(axis=1) - px.min(axis=1) >= 0.35)
                   | (py.max(axis=1) - py.min(axis=1) >= 0.35))
            if not ok.any():
                continue
            px, py, level = px[ok], py[ok], level[ok]

            coords = np.empty((len(px), 6), dtype=np.float64)
            coords[:, 0::2] = px
            coords[:, 1::2] = py
            coords_parts.append(coords)
            level_parts.append(level)
            palette = self._palette(item["color"])
            color_parts.append([palette[i] for i in level.tolist()])
            depth_parts.append(z[F[ok]].mean(axis=1))

        if not coords_parts:
            return 0

        coords = np.concatenate(coords_parts, axis=0)
        depths = np.concatenate(depth_parts, axis=0)
        colors: list[str] = []
        for part in color_parts:
            colors.extend(part)

        # 远 -> 近，一次全局排序 (不要每帧做几十万个 tuple 的 sort)
        order = np.argsort(depths).tolist()
        polys = coords.tolist()

        create_polygon = self.canvas.create_polygon
        for i in order:
            create_polygon(polys[i], fill=colors[i], outline="")
        return len(order)


# ==========================================================================
# CLI
# ==========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="URDF 查看器 (骨架 + 外观 mesh, tkinter)")
    parser.add_argument("-c", "--config", default=str(DEFAULT_CONFIG),
                        help=f"YAML 配置 (默认 {DEFAULT_CONFIG})")
    parser.add_argument("--urdf", default=None, help="直接指定 URDF，覆盖 --config 中的 urdf")
    parser.add_argument("--base-link", default=None, help="base link (默认 URDF 根 link)")
    parser.add_argument("--ee-link", default=None, help="末端 link (默认配置里的 end_effector_link)")
    parser.add_argument("--pose", default=None,
                        help="位姿 JSON (urdf_probe.py pose --save 生成)")
    parser.add_argument("--visual", action=argparse.BooleanOptionalAction, default=True,
                        help="显示 URDF <visual> 外观 (默认开启；--no-visual 关闭)")
    parser.add_argument("--assets-dir", default=None,
                        help="mesh 资源目录 (可选；默认按 URDF 相对路径查找)")
    parser.add_argument("--mesh-max-faces", type=int, default=50000,
                        help="外观三角面总预算 (默认 50000；越小越流畅，"
                             "简化用顶点聚类，不会挖洞)")
    parser.add_argument("--mesh-scale", type=float, default=1.0,
                        help="mesh 全局缩放 (默认 1.0；STL 是 mm 时可设 0.001)")
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        urdf, base_link, ee_link = resolve_from_config(config_path)
    else:
        urdf, base_link, ee_link = None, None, None

    if args.urdf:
        urdf = Path(args.urdf)
    if urdf is None:
        parser.error("没有 URDF：请提供 --urdf 或一个存在的 --config")
    if args.base_link:
        base_link = args.base_link
    if args.ee_link:
        ee_link = args.ee_link

    model = UrdfModel(urdf)
    if ee_link is None:
        # 选关节数最多的叶子作为默认末端
        ee_link = max(model.leaves(), key=lambda l: len(model.chain_joints(l)))
    if ee_link not in model.links:
        parser.error(f"URDF 中没有末端 link: {ee_link}")

    pose = None
    if args.pose:
        with open(args.pose, "r", encoding="utf-8") as f:
            pose = json.load(f)

    root = tk.Tk()
    UrdfViewer(
        root, model, base_link, ee_link, pose,
        show_visual=args.visual,
        assets_dir=args.assets_dir,
        mesh_max_faces=args.mesh_max_faces,
        mesh_scale=args.mesh_scale,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
