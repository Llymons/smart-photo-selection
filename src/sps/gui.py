"""Desktop workbench for explainable, controllable photo selection.

Run from the repository with ``python -m sps.gui``.  The packaged executable
uses the same entry point.  Tkinter is used for the interface, Pillow for
letterboxed thumbnails, and the actual inference is entirely local.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from .gui_state import (
    SelectionWorkspace,
    WorkspaceError,
    asset_path,
    describe_controls,
    discover_data_root,
    preset_key_for,
    resource_path,
)
from .preference_controls import (
    CONTROL_DESCRIPTIONS,
    CONTROL_LABELS,
    CONTROL_ORDER,
    MAX_EMPHASIS,
    MIN_EMPHASIS,
    PRESETS,
    SelectionControls,
)


# Palette: warm paper, ink-blue navigation, muted gold accents.
BG = "#F4F1E9"
CARD = "#FFFEFA"
INK = "#172033"
MUTED = "#697386"
LINE = "#E4DED1"
NAVY = "#152239"
NAVY_LIGHT = "#223652"
NAVY_SOFT = "#30486A"
GOLD = "#D6A449"
GOLD_DARK = "#8B6116"
GOLD_PALE = "#FFF1D6"
TEAL = "#0F766E"
TEAL_DARK = "#0B5C55"
TEAL_PALE = "#DDF1EC"
CORAL = "#B8483F"
CORAL_PALE = "#FDE4E0"
BLUE = "#2F6094"
SLIDER_TROUGH = "#30486A"
FONT = "Microsoft YaHei UI"
NUM_FONT = "Georgia"

CARD_W = 166
CARD_H = 188
CARD_GAP = 10
GALLERY_COLS = 6


def _enable_dpi_awareness() -> None:
    """Render crisply and keep logical window size inside a scaled display."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _font(size: int, weight: str = "normal", family: str | None = None):
    return (family or FONT, size, weight)


class SpsApp(tk.Tk):
    """Main window; all inference/scoring state is delegated to Workspace."""

    def __init__(
        self,
        *,
        data_root: str | Path | None = None,
        model_path: str | Path | None = None,
        stability_path: str | Path | None = None,
        auto_load: bool = True,
    ):
        _enable_dpi_awareness()
        super().__init__()
        self.title("SPS · 智能选片工作台")
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width = min(1500, max(1180, screen_w - 80))
        height = min(940, max(720, screen_h - 110))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(1320, width), min(780, height))
        self.configure(bg=BG)
        self.option_add("*Font", (FONT, 10))
        self.option_add("*TCombobox*Listbox.font", (FONT, 10))
        try:
            icon = asset_path("app_icon.png")
            if icon:
                self._app_icon = ImageTk.PhotoImage(Image.open(icon).convert("RGBA"))
                self.iconphoto(True, self._app_icon)
        except Exception:
            self._app_icon = None

        resolved_model = Path(model_path) if model_path else resource_path("model.json")
        if resolved_model is None:
            raise WorkspaceError("找不到训练模型 model.json，无法启动选片。")
        self.workspace = SelectionWorkspace.from_model_path(resolved_model)
        self.model_path = resolved_model
        self.stability_path = (
            Path(stability_path) if stability_path else resource_path("stability.json")
        )

        self.controls = SelectionControls.default()
        self.current_group: str | None = None
        self.current_eval: dict[str, Any] | None = None
        self.selected_id: str | None = None
        self.active_tab = "decision"
        self._photo_cache: dict[tuple[str, int, int], ImageTk.PhotoImage] = {}
        self._cards: dict[str, tk.Frame] = {}
        self._slider_vars: dict[str, tk.DoubleVar] = {}
        self._slider_value_labels: dict[str, tk.Label] = {}
        self._preset_buttons: dict[str, tk.Button] = {}
        self._pending_rescore: str | None = None
        self._suppress_slider = False
        self._detail_children: list[tk.Widget] = []

        self._build_styles()
        self._build_header()
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)
        self._build_sidebar(body)
        self._build_main(body)
        self._render_empty_or_loading("点击左侧「打开组照目录」，选择包含各组子文件夹的目录。")

        if auto_load:
            root = Path(data_root) if data_root else discover_data_root()
            if root is not None and root.is_dir():
                try:
                    self.load_root(root)
                except WorkspaceError as exc:
                    if data_root is not None:
                        raise
                    self._set_status(str(exc))
        else:
            self._set_status("尚未打开数据目录")

    # ------------------------------------------------------------------ #
    # Small reusable widgets
    # ------------------------------------------------------------------ #
    def _build_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "SPS.TCombobox", fieldbackground=NAVY_LIGHT, background=NAVY_LIGHT,
            foreground="#FFFFFF", arrowcolor=GOLD, bordercolor=NAVY_SOFT,
            lightcolor=NAVY_SOFT, darkcolor=NAVY_SOFT, padding=6,
        )
        style.map(
            "SPS.TCombobox",
            fieldbackground=[("readonly", NAVY_LIGHT)],
            foreground=[("readonly", "#FFFFFF")],
            selectbackground=[("readonly", NAVY_LIGHT)],
            selectforeground=[("readonly", "#FFFFFF")],
        )

    def _button(
        self, parent, text: str, command, *, bg: str, fg: str,
        hover: str | None = None, size: int = 10, bold: bool = True,
        padx: int = 12, pady: int = 7, **kwargs,
    ) -> tk.Button:
        button = tk.Button(
            parent, text=text, command=command, bg=bg, fg=fg,
            activebackground=hover or bg, activeforeground=fg,
            relief="flat", bd=0, highlightthickness=0, cursor="hand2",
            font=_font(size, "bold" if bold else "normal"),
            padx=padx, pady=pady, **kwargs,
        )
        if hover:
            button.bind("<Enter>", lambda _e: button.configure(bg=hover))
            button.bind("<Leave>", lambda _e: button.configure(bg=bg))
        return button

    # ------------------------------------------------------------------ #
    # Chrome: header, sidebar, main skeleton
    # ------------------------------------------------------------------ #
    def _build_header(self) -> None:
        header = tk.Frame(self, bg=CARD, height=78)
        header.pack(fill="x")
        header.pack_propagate(False)
        left = tk.Frame(header, bg=CARD)
        left.pack(side="left", padx=24, pady=10)
        mark = tk.Canvas(left, width=40, height=40, bg=CARD, highlightthickness=0)
        mark.pack(side="left", padx=(0, 12))
        mark.create_oval(2, 2, 38, 38, fill=NAVY, outline=NAVY)
        mark.create_oval(11, 11, 29, 29, fill=GOLD, outline=GOLD)
        mark.create_oval(16, 16, 24, 24, fill=NAVY, outline=NAVY)
        mark.create_oval(26, 8, 31, 13, fill=CARD, outline=CARD)
        title_box = tk.Frame(left, bg=CARD)
        title_box.pack(side="left")
        tk.Label(title_box, text="SPS · 智能选片工作台", bg=CARD, fg=INK,
                 font=_font(17, "bold")).pack(anchor="w")
        tk.Label(title_box, text="组照相对偏好  ·  可解释  ·  可控选片",
                 bg=CARD, fg=MUTED, font=_font(9)).pack(anchor="w", pady=(2, 0))
        right = tk.Frame(header, bg=CARD)
        right.pack(side="right", padx=24)
        feature_count = len(self.workspace.model.feature_names)
        tk.Label(right, text="●  离线模型已加载", bg=CARD, fg=TEAL,
                 font=_font(9, "bold")).pack(side="right", padx=(0, 12))
        tk.Label(right, text=f"偏好排序器  ·  {feature_count} 维特征  ·  {feature_count} 个可学习权重",
                 bg=CARD, fg=MUTED, font=_font(9)).pack(side="right")
        tk.Frame(self, bg=LINE, height=1).pack(fill="x")

    def _section_label(self, parent, zh: str, en: str) -> None:
        row = tk.Frame(parent, bg=NAVY)
        row.pack(fill="x", padx=24, pady=(18, 8))
        tk.Label(row, text=zh, bg=NAVY, fg="#FFFFFF",
                 font=_font(11, "bold")).pack(side="left")
        tk.Label(row, text="  " + en, bg=NAVY, fg=GOLD,
                 font=_font(8, "bold")).pack(side="left", pady=(3, 0))

    def _build_sidebar(self, body: tk.Frame) -> None:
        side = tk.Frame(body, bg=NAVY, width=326)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.sidebar = side

        # Bottom actions are packed first so they stay visible.
        bottom = tk.Frame(side, bg=NAVY)
        bottom.pack(side="bottom", fill="x", padx=24, pady=(8, 18))
        self.export_all_button = self._button(
            bottom, "导出整批排序 CSV", self._export_all, bg=GOLD, fg=NAVY,
            hover="#E5B65D", padx=12, pady=9,
        )
        self.export_all_button.pack(fill="x")
        self.export_one_button = self._button(
            bottom, "导出当前组 CSV", self._export_current,
            bg=NAVY_LIGHT, fg="#E7ECF4", hover=NAVY_SOFT, size=9, pady=6,
        )
        self.export_one_button.pack(fill="x", pady=(7, 0))
        self.side_status = tk.Label(
            bottom, text="", bg=NAVY, fg="#AFC0D6", font=_font(8),
            wraplength=270, justify="left", anchor="w",
        )
        self.side_status.pack(fill="x", pady=(8, 0))

        # Data selection.
        self._section_label(side, "数据", "DATASET")
        self.open_button = self._button(
            side, "打开组照目录…", self._choose_root, bg=GOLD, fg=NAVY,
            hover="#E5B65D", padx=12, pady=8,
        )
        self.open_button.pack(fill="x", padx=24)
        self.dataset_name = tk.Label(
            side, text="尚未载入", bg=NAVY, fg="#FFFFFF",
            font=_font(10, "bold"), anchor="w",
        )
        self.dataset_name.pack(fill="x", padx=24, pady=(9, 0))
        self.dataset_meta = tk.Label(
            side, text="", bg=NAVY, fg="#AFC0D6", font=_font(8),
            anchor="w", justify="left", wraplength=278,
        )
        self.dataset_meta.pack(fill="x", padx=24, pady=(2, 0))
        group_row = tk.Frame(side, bg=NAVY)
        group_row.pack(fill="x", padx=24, pady=(10, 0))
        self.prev_group_button = self._button(
            group_row, "‹", lambda: self._step_group(-1), bg=NAVY_LIGHT,
            fg="#FFFFFF", hover=NAVY_SOFT, size=13, padx=9, pady=2,
        )
        self.prev_group_button.pack(side="left")
        self.group_var = tk.StringVar()
        self.group_combo = ttk.Combobox(
            group_row, textvariable=self.group_var, state="readonly",
            style="SPS.TCombobox", width=16, font=_font(10, "bold"),
        )
        self.group_combo.pack(side="left", fill="x", expand=True, padx=6)
        self.group_combo.bind("<<ComboboxSelected>>", self._on_group_combo)
        self.next_group_button = self._button(
            group_row, "›", lambda: self._step_group(1), bg=NAVY_LIGHT,
            fg="#FFFFFF", hover=NAVY_SOFT, size=13, padx=9, pady=2,
        )
        self.next_group_button.pack(side="right")

        # Preference controls.
        self._section_label(side, "偏好控制", "CONTROLS")
        preset_grid = tk.Frame(side, bg=NAVY)
        preset_grid.pack(fill="x", padx=24)
        short_labels = {
            "balanced": "均衡默认", "detail_focus": "清晰细节",
            "composition_focus": "构图平衡", "vivid_color": "明艳色彩",
        }
        for index, key in enumerate(("balanced", "detail_focus", "composition_focus", "vivid_color")):
            button = self._button(
                preset_grid, short_labels[key], lambda k=key: self._apply_preset(k),
                bg=NAVY_LIGHT, fg="#DDE5F0", hover=None, size=9,
                padx=6, pady=5,
            )
            button.bind("<Enter>", lambda _e, k=key: self._hover_preset(k, True))
            button.bind("<Leave>", lambda _e, k=key: self._hover_preset(k, False))
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=3, pady=3)
            self._preset_buttons[key] = button
        preset_grid.grid_columnconfigure(0, weight=1)
        preset_grid.grid_columnconfigure(1, weight=1)

        sliders = tk.Frame(side, bg=NAVY)
        sliders.pack(fill="x", padx=24, pady=(9, 0))
        for name in CONTROL_ORDER:
            block = tk.Frame(sliders, bg=NAVY)
            block.pack(fill="x", pady=(4, 1))
            head = tk.Frame(block, bg=NAVY)
            head.pack(fill="x")
            tk.Label(head, text=CONTROL_LABELS[name], bg=NAVY, fg="#FFFFFF",
                     font=_font(9, "bold")).pack(side="left")
            value_label = tk.Label(head, text="×1.00", bg=NAVY, fg=GOLD,
                                   font=_font(9, "bold"))
            value_label.pack(side="right")
            self._slider_value_labels[name] = value_label
            variable = tk.DoubleVar(value=1.0)
            self._slider_vars[name] = variable
            variable.trace_add("write", lambda *_args, n=name: self._on_slider_changed(n))
            scale = tk.Scale(
                block, from_=MIN_EMPHASIS, to=MAX_EMPHASIS, resolution=0.05,
                orient="horizontal", variable=variable, showvalue=False,
                bg=NAVY, troughcolor=SLIDER_TROUGH, activebackground=GOLD,
                highlightthickness=0, bd=0, sliderrelief="flat", sliderlength=17,
                width=9, length=272,
            )
            scale.pack(fill="x", pady=(1, 0))
        tk.Label(
            sliders, text="1 默认  ·  0 关闭  ·  负值反转",
            bg=NAVY, fg="#9FB2CA", font=_font(8), anchor="w",
        ).pack(fill="x", pady=(5, 0))
        self.reset_button = self._button(
            side, "恢复训练默认", self._reset_controls, bg=NAVY,
            fg="#DDE5F0", hover=NAVY_LIGHT, size=9, pady=5,
        )
        self.reset_button.pack(fill="x", padx=24, pady=(6, 0))

    def _build_main(self, body: tk.Frame) -> None:
        main = tk.Frame(body, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        self.main = main
        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", padx=24, pady=(15, 0))
        self.group_title = tk.Label(header, text="智能选片", bg=BG, fg=INK, font=_font(19, "bold"))
        self.group_title.pack(side="left")
        self.group_subtitle = tk.Label(header, text="请选择组照目录", bg=BG, fg=MUTED, font=_font(9))
        self.group_subtitle.pack(side="left", padx=(12, 0), pady=(7, 0))
        self.control_badge = tk.Label(
            header, text="预设：均衡（训练默认）", bg="#E6EBF3", fg=NAVY,
            font=_font(9, "bold"), padx=11, pady=4,
        )
        self.control_badge.pack(side="right", pady=(3, 0))

        # Result summary card.
        self.summary = tk.Frame(main, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        self.summary.pack(fill="x", padx=24, pady=(11, 0))
        self.summary_accent = tk.Frame(self.summary, bg=TEAL, width=5)
        self.summary_accent.pack(side="left", fill="y")
        top_box = tk.Frame(self.summary, bg=CARD)
        top_box.pack(side="left", padx=(17, 20), pady=12)
        tk.Label(top_box, text="系统首选  /  TOP PICK", bg=CARD, fg=MUTED,
                 font=_font(8, "bold")).pack(anchor="w")
        self.top_id_label = tk.Label(top_box, text="—", bg=CARD, fg=NAVY,
                                     font=_font(31, "bold", NUM_FONT))
        self.top_id_label.pack(anchor="w", pady=(0, 0))
        tk.Frame(self.summary, bg=LINE, width=1).pack(side="left", fill="y", pady=16)
        info = tk.Frame(self.summary, bg=CARD)
        info.pack(side="left", fill="both", expand=True, padx=20, pady=13)
        self.lead_label = tk.Label(info, text="等待分析…", bg=CARD, fg=INK,
                                   font=_font(13, "bold"), anchor="w")
        self.lead_label.pack(fill="x")
        self.margin_detail = tk.Label(info, text="", bg=CARD, fg=MUTED,
                                      font=_font(9), anchor="w")
        self.margin_detail.pack(fill="x", pady=(3, 6))
        badges = tk.Frame(info, bg=CARD)
        badges.pack(fill="x")
        self.margin_badge = tk.Label(badges, bg="#EEF0F3", fg=MUTED, font=_font(8, "bold"), padx=9, pady=3)
        self.margin_badge.pack(side="left")
        self.stability_badge = tk.Label(badges, bg="#EEF0F3", fg=MUTED, font=_font(8, "bold"), padx=9, pady=3)
        self.stability_badge.pack(side="left", padx=(8, 0))
        self.review_badge = tk.Label(badges, bg=TEAL_PALE, fg=TEAL_DARK, font=_font(8, "bold"), padx=9, pady=3)
        self.review_badge.pack(side="left", padx=(8, 0))

        # Candidate gallery.
        gallery_head = tk.Frame(main, bg=BG)
        gallery_head.pack(fill="x", padx=24, pady=(12, 4))
        tk.Label(gallery_head, text="候选排名", bg=BG, fg=INK, font=_font(12, "bold")).pack(side="left")
        tk.Label(gallery_head, text="点击卡片查看该候选；高亮边框表示当前查看",
                 bg=BG, fg=MUTED, font=_font(8)).pack(side="right", pady=(3, 0))
        self.gallery_canvas = tk.Canvas(main, bg=BG, highlightthickness=0, height=CARD_H)
        self.gallery_canvas.pack(fill="x", padx=24)
        self.gallery_inner = tk.Frame(self.gallery_canvas, bg=BG)
        self._gallery_window = self.gallery_canvas.create_window(
            (0, 0), window=self.gallery_inner, anchor="nw",
        )
        self.gallery_canvas.bind(
            "<Configure>",
            lambda event: self.gallery_canvas.itemconfigure(self._gallery_window, width=event.width),
        )
        self.gallery_canvas.bind("<MouseWheel>", self._on_gallery_wheel)

        # Detail tabs.
        tabs = tk.Frame(main, bg=BG)
        tabs.pack(fill="x", padx=24, pady=(8, 0))
        self.tab_buttons: dict[str, tk.Button] = {}
        for key, text in (
            ("decision", "① 决策卡"),
            ("flip", "② 可控翻转"),
            ("review", "③ 复核与稳健性"),
        ):
            button = self._button(
                tabs, text, lambda k=key: self._set_tab(k), bg=BG, fg=MUTED,
                hover="#E8E3D8", size=10, padx=12, pady=6,
            )
            button.pack(side="left", padx=(0, 4))
            self.tab_buttons[key] = button
        self.detail_frame = tk.Frame(main, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        self.detail_frame.pack(fill="both", expand=True, padx=24, pady=(5, 6))
        self.status_label = tk.Label(main, text="", bg=BG, fg=MUTED,
                                     font=_font(8), anchor="w")
        self.status_label.pack(fill="x", padx=24, pady=(0, 5))
        self._refresh_tab_buttons()

    # ------------------------------------------------------------------ #
    # Dataset/group loading
    # ------------------------------------------------------------------ #
    def _choose_root(self) -> None:
        initial = self.workspace.root.parent if self.workspace.root else Path.cwd()
        chosen = filedialog.askdirectory(
            parent=self, initialdir=str(initial), title="选择组照数据目录",
        )
        if chosen:
            try:
                self.load_root(chosen)
            except WorkspaceError as exc:
                messagebox.showerror("无法打开目录", str(exc), parent=self)

    def load_root(self, root: str | Path) -> None:
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            groups = self.workspace.load_root(root)
        finally:
            self.configure(cursor="")
        stability_note = "未加载重训稳定性报告"
        if self.stability_path and Path(self.stability_path).is_file():
            try:
                report = json.loads(Path(self.stability_path).read_text(encoding="utf-8"))
                matched, stability_note = self.workspace.attach_stability(report)
            except Exception as exc:  # corrupted auxiliary file should not block ranking
                matched, stability_note = False, f"稳定性报告读取失败：{exc}"
        self.dataset_name.configure(text=self.workspace.root.name)
        self.dataset_meta.configure(text=str(self.workspace.root))
        self.group_combo.configure(values=self.workspace.group_names)
        self.side_status.configure(
            text=f"{len(self.workspace.groups)} 组 · {self.workspace.candidate_count} 张候选\n{stability_note}"
        )
        self._update_control_visuals()
        self.current_group = None
        self.current_eval = None
        self.selected_id = None
        self._load_group(groups[0].name)

    def _load_group(self, name: str) -> None:
        self.current_group = name
        self.group_var.set(name)
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            self.current_eval = self.workspace.evaluate(name, self.controls)
        finally:
            self.configure(cursor="")
        self.selected_id = self.current_eval["records"][0]["id"]
        self._build_gallery()
        self._update_analysis_views(first_group_load=True)

    def _step_group(self, delta: int) -> None:
        if not self.workspace.groups:
            return
        names = self.workspace.group_names
        index = names.index(self.current_group) if self.current_group in names else 0
        self._load_group(names[(index + delta) % len(names)])

    def _on_group_combo(self, _event=None) -> None:
        name = self.group_var.get()
        if name and name != self.current_group and name in self.workspace.group_names:
            self._load_group(name)

    # ------------------------------------------------------------------ #
    # Controls
    # ------------------------------------------------------------------ #
    def _on_slider_changed(self, name: str) -> None:
        if self._suppress_slider:
            return
        try:
            values = {key: round(float(var.get()), 3) for key, var in self._slider_vars.items()}
            self.controls = SelectionControls(values, name="custom")
        except (tk.TclError, ValueError):
            return
        self._update_control_visuals()
        if self.current_group is not None:
            if self._pending_rescore is not None:
                self.after_cancel(self._pending_rescore)
            self._pending_rescore = self.after(70, self._rescore_current)

    def _set_controls(self, controls: SelectionControls, *, rescore: bool = True) -> None:
        self._suppress_slider = True
        try:
            for key, var in self._slider_vars.items():
                var.set(float(controls.emphasis[key]))
        finally:
            self._suppress_slider = False
        self.controls = controls
        self._update_control_visuals()
        if rescore:
            self._rescore_current()

    def _apply_preset(self, key: str) -> None:
        self._set_controls(SelectionControls.from_preset(key))

    def _reset_controls(self) -> None:
        self._set_controls(SelectionControls.from_preset("balanced"))

    def _update_control_visuals(self) -> None:
        key = preset_key_for(self.controls)
        for name, label in self._slider_value_labels.items():
            value = self.controls.emphasis[name]
            label.configure(text=f"×{value:.2f}", fg=CORAL if value < 0 else (MUTED if value == 0 else GOLD))
        for preset, button in self._preset_buttons.items():
            active = preset == key
            button.configure(
                bg=GOLD if active else NAVY_LIGHT,
                fg=NAVY if active else "#DDE5F0",
            )
        self.control_badge.configure(text=describe_controls(self.controls))

    def _hover_preset(self, key: str, entering: bool) -> None:
        if preset_key_for(self.controls) == key:
            return
        self._preset_buttons[key].configure(bg=NAVY_SOFT if entering else NAVY_LIGHT)

    def _rescore_current(self) -> None:
        self._pending_rescore = None
        if self.current_group is None or self.current_eval is None:
            return
        start = time.perf_counter()
        try:
            evaluated = self.workspace.evaluate(self.current_group, self.controls)
        except Exception as exc:
            messagebox.showerror("重新排序失败", str(exc), parent=self)
            return
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.current_eval = evaluated
        ids = [record["id"] for record in evaluated["records"]]
        if self.selected_id not in ids:
            self.selected_id = ids[0]
        self._build_gallery()
        self._update_analysis_views(first_group_load=False, rescore_ms=elapsed_ms)

    # ------------------------------------------------------------------ #
    # Gallery
    # ------------------------------------------------------------------ #
    def _photo(self, path: str, width: int, height: int) -> ImageTk.PhotoImage:
        key = (path, width, height)
        if key not in self._photo_cache:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (width, height), "#101827")
                canvas.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
            self._photo_cache[key] = ImageTk.PhotoImage(canvas)
        return self._photo_cache[key]

    def _build_gallery(self) -> None:
        for child in self.gallery_inner.winfo_children():
            child.destroy()
        self._cards.clear()
        if not self.current_eval:
            self.gallery_canvas.configure(height=CARD_H)
            return
        records = self.current_eval["records"]
        for index, record in enumerate(records):
            row, col = divmod(index, GALLERY_COLS)
            is_top = record["rank"] == 1
            selected = record["id"] == self.selected_id
            border = GOLD if is_top else (BLUE if selected else LINE)
            thickness = 2 if (selected or is_top) else 1
            card = tk.Frame(
                self.gallery_inner, bg=CARD, width=CARD_W, height=CARD_H,
                highlightbackground=border, highlightthickness=thickness,
                cursor="hand2",
            )
            card.grid(row=row, column=col, padx=CARD_GAP // 2, pady=(0, CARD_GAP), sticky="nw")
            card.grid_propagate(False)
            card.pack_propagate(False)
            self._cards[record["id"]] = card
            top_line = tk.Frame(card, bg=CARD)
            top_line.pack(fill="x", padx=9, pady=(6, 0))
            badge_text = "NO.1  首选" if is_top else f"NO.{record['rank']}"
            badge = tk.Label(
                top_line, text=badge_text, bg=CARD,
                fg=GOLD_DARK if is_top else MUTED, font=_font(8, "bold"),
            )
            badge.pack(side="left")
            score_label = tk.Label(
                top_line, text=f"{record['score']:+.3f}", bg=CARD,
                fg=GOLD_DARK if is_top else MUTED, font=_font(8, "bold"),
            )
            score_label.pack(side="right")
            photo = self._photo(record["path"], 142, 88)
            image_label = tk.Label(card, image=photo, bg="#101827", bd=0)
            image_label.image = photo
            image_label.pack(padx=9, pady=(5, 4))
            name_row = tk.Frame(card, bg=CARD)
            name_row.pack(fill="x", padx=10)
            name_label = tk.Label(
                name_row, text=record["name"], bg=CARD, fg=INK,
                font=_font(12, "bold"),
            )
            name_label.pack(side="left")
            if is_top:
                tk.Label(name_row, text="最佳", bg=TEAL_PALE, fg=TEAL_DARK,
                         font=_font(7, "bold"), padx=5, pady=1).pack(side="right")
            for widget in (card, top_line, badge, score_label, image_label, name_row, name_label):
                widget.bind("<Button-1>", lambda _e, cid=record["id"]: self._select_candidate(cid))
        rows = (len(records) + GALLERY_COLS - 1) // GALLERY_COLS
        height = rows * CARD_H + max(0, rows - 1) * CARD_GAP
        self.gallery_canvas.configure(height=height, scrollregion=(0, 0, 0, height))

    def _on_gallery_wheel(self, event) -> None:
        # With at most 12 candidates the two rows fit without scrolling.
        self.gallery_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _refresh_card_borders(self) -> None:
        if not self.current_eval:
            return
        for record in self.current_eval["records"]:
            card = self._cards.get(record["id"])
            if card is None:
                continue
            is_top = record["rank"] == 1
            selected = record["id"] == self.selected_id
            card.configure(
                highlightbackground=GOLD if is_top else (BLUE if selected else LINE),
                highlightthickness=2 if (is_top or selected) else 1,
            )

    def _select_candidate(self, candidate_id: str) -> None:
        if self.selected_id == candidate_id:
            return
        self.selected_id = candidate_id
        self._refresh_card_borders()
        self._render_detail()

    # ------------------------------------------------------------------ #
    # Summary, tabs and detail rendering
    # ------------------------------------------------------------------ #
    def _update_analysis_views(self, *, first_group_load: bool, rescore_ms: float | None = None) -> None:
        evaluated = self.current_eval
        if evaluated is None:
            return
        group = self.workspace.group(self.current_group)
        records = evaluated["records"]
        card = evaluated["card"]
        top = records[0]
        self.group_title.configure(text=f"{group.name}")
        self.group_subtitle.configure(text=f"{len(records)} 张候选  ·  直接评价完整取景，不重新裁剪")
        self.top_id_label.configure(text=top["id"])
        if card["runner_up"]:
            self.lead_label.configure(
                text=f"系统首选 {top['id']}  ·  领先次选 {card['runner_up']} {card['score_margin']:.3f} 分"
            )
            self.margin_detail.configure(
                text=f"相对分差 {card['relative_margin'] * 100:.1f}%  ·  综合偏好分 {top['score']:+.3f}"
            )
        else:
            self.lead_label.configure(text=f"本组仅有候选 {top['id']}")
            self.margin_detail.configure(text=f"综合偏好分 {top['score']:+.3f}")

        margin_styles = {
            "narrow": ("分差较小 · 建议复核", GOLD_PALE, "#875800"),
            "moderate": ("分差中等", "#E8EEF8", BLUE),
            "clear": ("分差清晰", TEAL_PALE, TEAL_DARK),
            "single_candidate": ("单候选", "#EEF0F3", MUTED),
        }
        margin_text, margin_bg, margin_fg = margin_styles.get(
            card["margin_level"], ("分差提示", "#EEF0F3", MUTED),
        )
        self.margin_badge.configure(text=margin_text, bg=margin_bg, fg=margin_fg)
        stable = evaluated.get("stability")
        if stable is None:
            self.stability_badge.configure(text="重训报告未匹配", bg="#EEF0F3", fg=MUTED)
        else:
            styles = {
                "high": (TEAL_PALE, TEAL_DARK),
                "medium": (GOLD_PALE, "#875800"),
                "low": (CORAL_PALE, "#963027"),
            }
            bg, fg = styles[stable["stability_level"]]
            level_zh = {"high": "高", "medium": "中", "low": "低"}[stable["stability_level"]]
            consensus_label = "重训共识" if self.controls.is_default() else "默认首选共识"
            self.stability_badge.configure(
                text=f"{consensus_label} {stable['base_top_support']}/{stable['refits']} · {level_zh}",
                bg=bg, fg=fg,
            )
        if evaluated["review_recommended"]:
            text = "建议人工复核"
            if "相对分差较小" in evaluated["review_reasons"] and "重训共识未达高" in evaluated["review_reasons"]:
                text = "两路提示 · 建议复核"
            self.review_badge.configure(text=text, bg=GOLD_PALE, fg="#875800")
            self.summary_accent.configure(bg=GOLD)
        else:
            passed = "两路提示均通过" if self.controls.is_default() else "当前分差未触发复核"
            self.review_badge.configure(text=passed, bg=TEAL_PALE, fg=TEAL_DARK)
            self.summary_accent.configure(bg=TEAL)
        self._refresh_tab_buttons()
        self._render_detail()
        elapsed_note = f" · 重排 {rescore_ms:.1f} ms" if rescore_ms is not None else ""
        if first_group_load:
            self._set_status(f"已分析 {group.name} · {len(records)} 张候选{elapsed_note}  ·  特征已缓存，拖动滑杆即时重排")
        else:
            self._set_status(f"{describe_controls(self.controls)} · {group.name}{elapsed_note}")

    def _set_tab(self, key: str) -> None:
        if key == self.active_tab:
            return
        self.active_tab = key
        self._refresh_tab_buttons()
        self._render_detail()

    def _refresh_tab_buttons(self) -> None:
        for key, button in self.tab_buttons.items():
            active = key == self.active_tab
            button.configure(
                bg=NAVY if active else BG, fg="#FFFFFF" if active else MUTED,
                activebackground=NAVY if active else "#E8E3D8",
                activeforeground="#FFFFFF" if active else MUTED,
            )

    def _clear_detail(self) -> None:
        for child in self.detail_frame.winfo_children():
            child.destroy()

    def _render_empty_or_loading(self, message: str) -> None:
        self._clear_detail()
        tk.Label(self.detail_frame, text=message, bg=CARD, fg=MUTED,
                 font=_font(11)).pack(pady=40)

    def _render_detail(self) -> None:
        self._clear_detail()
        if not self.current_eval:
            self._render_empty_or_loading("选择一组照片后，这里会显示决策解释、翻转阈值与稳健性提示。")
            return
        if self.active_tab == "decision":
            self._render_decision_tab()
        elif self.active_tab == "flip":
            self._render_flip_tab()
        else:
            self._render_review_tab()

    def _selected_notice(self, parent) -> None:
        records = self.current_eval["records"]
        selected = next(r for r in records if r["id"] == self.selected_id)
        top = records[0]
        if selected["id"] == top["id"]:
            text = f"当前查看：系统首选 {selected['name']}  ｜  综合偏好分 {selected['score']:+.3f}"
            color = GOLD_DARK
        else:
            text = (
                f"当前查看：第 {selected['rank']} 名 {selected['name']}  ｜  "
                f"得分 {selected['score']:+.3f}，比首选低 {top['score'] - selected['score']:.3f} 分"
            )
            color = BLUE
        tk.Label(parent, text=text, bg=CARD, fg=color, font=_font(9, "bold"),
                 anchor="w").pack(fill="x", padx=20, pady=(10, 0))

    def _render_decision_tab(self) -> None:
        frame = self.detail_frame
        self._selected_notice(frame)
        card = self.current_eval["card"]
        if card["runner_up"] is None:
            tk.Label(frame, text=card["summary"], bg=CARD, fg=INK, font=_font(11),
                     wraplength=980, justify="left", anchor="w").pack(
                fill="x", padx=20, pady=(10, 16))
            return
        readable = card["summary"].replace(
            "。相对第二名的主要优势：", "。\n主要优势：",
        ).replace("。需要接受的取舍：", "\n需要接受的取舍：")
        tk.Label(
            frame, text=readable, bg=CARD, fg=INK, font=_font(10),
            wraplength=1040, justify="left", anchor="w",
        ).pack(fill="x", padx=20, pady=(8, 7))
        criteria_box = tk.Frame(frame, bg=CARD)
        criteria_box.pack(fill="x", padx=20, pady=(0, 8))
        max_abs = max(abs(item["advantage_vs_runner"]) for item in card["criteria"]) or 1.0
        for item in card["criteria"]:
            row = tk.Frame(criteria_box, bg=CARD)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=item["label"], bg=CARD, fg=INK, font=_font(9, "bold"),
                     width=14, anchor="w").pack(side="left")
            canvas = tk.Canvas(row, width=300, height=14, bg="#ECE9E1", highlightthickness=0)
            canvas.pack(side="left", padx=(4, 10))
            canvas.create_line(150, 1, 150, 13, fill="#B8B2A7")
            delta = item["advantage_vs_runner"]
            extent = int(abs(delta) / max_abs * 144)
            if delta >= 0:
                canvas.create_rectangle(150, 2, 150 + extent, 12, fill=TEAL, outline="")
            else:
                canvas.create_rectangle(150 - extent, 2, 150, 12, fill=CORAL, outline="")
            color = TEAL_DARK if delta > 0 else (CORAL if delta < 0 else MUTED)
            tk.Label(row, text=f"{delta:+.3f}", bg=CARD, fg=color, font=_font(9, "bold"),
                     width=8, anchor="e").pack(side="left")
            tk.Label(row, text="相对次选领先" if delta > 0 else ("相对次选落后" if delta < 0 else "持平"),
                     bg=CARD, fg=MUTED, font=_font(8), anchor="w").pack(side="left", padx=(8, 0))
        tk.Label(frame, text="条形长度为四类线索贡献差的相对大小；这是线性模型的加性归因，不是人类视觉的因果解释。",
                 bg=CARD, fg=MUTED, font=_font(8), anchor="w").pack(fill="x", padx=20, pady=(0, 6))

    def _render_flip_tab(self) -> None:
        frame = self.detail_frame
        self._selected_notice(frame)
        flip = self.current_eval["card"]["flip_thresholds"]
        most = flip.get("most_sensitive")
        if most:
            direction = "提高" if most["direction"] == "increase" else "降低"
            headline = (
                f"最敏感的偏好：{most['label']} 从 ×{most['from_factor']:.2f} {direction}到 "
                f"×{most['to_factor']:.3f} 时，{most['challenger']} 追平 {flip['top']}；越过该阈值才会反超。"
            )
        else:
            headline = "当前控制范围内，没有单一控制能把挑战者推到首选位置。"
        tk.Label(frame, text=headline, bg=CARD, fg=INK, font=_font(10, "bold"),
                 wraplength=1040, justify="left", anchor="w").pack(
            fill="x", padx=20, pady=(8, 6))
        box = tk.Frame(frame, bg=CARD)
        box.pack(fill="x", padx=20, pady=(0, 5))
        for name in CONTROL_ORDER:
            item = flip["controls"][name]
            row = tk.Frame(box, bg="#FAF8F2", highlightbackground=LINE, highlightthickness=1)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=CONTROL_LABELS[name], bg="#FAF8F2", fg=INK,
                     font=_font(9, "bold"), width=14, anchor="w").pack(side="left", padx=(10, 4), pady=4)
            current = item["current_factor"]
            factor_color = CORAL if current < 0 else (MUTED if current == 0 else GOLD_DARK)
            tk.Label(row, text=f"当前 ×{current:.2f}", bg="#FAF8F2", fg=factor_color,
                     font=_font(9, "bold"), width=11, anchor="w").pack(side="left")
            if not item["available"]:
                tk.Label(row, text="当前系数 ≤ 0，贡献消失或反向，不做比例外推；可直接拖动滑杆观察实际重排。",
                         bg="#FAF8F2", fg=MUTED, font=_font(8), anchor="w").pack(side="left", padx=(4, 6))
                continue
            parts = []
            if item["increase"]:
                event = item["increase"]
                parts.append(f"↑ 提到 ×{event['factor']:.3f} → {event['challenger']} 追平")
            else:
                parts.append(f"↑ 到 ×{MAX_EMPHASIS:g} 内不翻转")
            if item["decrease"]:
                event = item["decrease"]
                parts.append(f"↓ 降到 ×{event['factor']:.3f} → {event['challenger']} 追平")
            else:
                parts.append(f"↓ 到 ×{MIN_EMPHASIS:g} 内不翻转")
            tk.Label(row, text="    ｜    ".join(parts), bg="#FAF8F2", fg=TEAL_DARK,
                     font=_font(8), anchor="w").pack(side="left", padx=(4, 6))
        tk.Label(frame, text="阈值由受控分数的精确线性关系解出；它表示模型推荐何时改变，不代表照片何时变美。",
                 bg=CARD, fg=MUTED, font=_font(8), anchor="w").pack(fill="x", padx=20, pady=(0, 6))

    def _render_review_tab(self) -> None:
        frame = self.detail_frame
        self._selected_notice(frame)
        evaluated = self.current_eval
        card = evaluated["card"]
        stable = evaluated["stability"]
        body = tk.Frame(frame, bg=CARD)
        body.pack(fill="both", expand=True, padx=20, pady=(8, 8))
        left = tk.Frame(body, bg=CARD)
        left.pack(side="left", fill="both", expand=True)
        if evaluated["review_recommended"]:
            verdict, color, bg = "建议人工复核", "#875800", GOLD_PALE
            why = "触发原因：" + "、".join(evaluated["review_reasons"])
        else:
            if self.controls.is_default():
                verdict, color, bg = "两路提示均通过", TEAL_DARK, TEAL_PALE
                why = "相对分差清晰，且重训共识达到高等级。"
            else:
                verdict, color, bg = "当前偏好下分差未触发复核", TEAL_DARK, TEAL_PALE
                why = "当前为可控偏好；重训报告仅针对训练默认首选，不套用于受控后的新首选。"
        tk.Label(left, text=verdict, bg=bg, fg=color, font=_font(11, "bold"),
                 padx=10, pady=3).pack(anchor="w")
        tk.Label(left, text=why, bg=CARD, fg=INK, font=_font(9, "bold"),
                 anchor="w").pack(fill="x", pady=(6, 3))
        level_zh = {"clear": "清晰", "moderate": "中等", "narrow": "较小", "single_candidate": "单候选"}
        margin_text = (
            f"分差证据：首选领先次选 {card['score_margin']:.3f} 分，"
            f"占组内分数跨度 {card['relative_margin'] * 100:.1f}%（{level_zh.get(card['margin_level'], card['margin_level'])}）。"
        )
        tk.Label(left, text=margin_text, bg=CARD, fg=INK, font=_font(9),
                 anchor="w", wraplength=500, justify="left").pack(fill="x", pady=(0, 4))
        if stable:
            lead_in = "重训证据：" if self.controls.is_default() else "重训证据（仅参考训练默认模型）："
            stab_text = (
                f"{lead_in}逐一留出训练场景重训 {stable['refits']} 次，"
                f"默认首选 {stable['base_top']} 获 {stable['base_top_support']}/{stable['refits']} 票"
                f"（{stable['base_top_frequency']:.0%}，稳定等级：{ {'high':'高','medium':'中','low':'低'}[stable['stability_level']] }）。"
            )
            tk.Label(left, text=stab_text, bg=CARD, fg=INK, font=_font(9),
                     anchor="w", wraplength=500, justify="left").pack(fill="x", pady=(0, 3))
        else:
            tk.Label(left, text="重训证据：当前目录未匹配到重训稳定性报告，本页仅显示分差与可控性提示。",
                     bg=CARD, fg=MUTED, font=_font(9), anchor="w", wraplength=500,
                     justify="left").pack(fill="x", pady=(0, 3))
        tk.Label(left, text="两路信号都是辅助提示，不是校准后的错误概率；复核队列不会自动改动提交排序。",
                 bg=CARD, fg=MUTED, font=_font(8), anchor="w", wraplength=500,
                 justify="left").pack(fill="x", pady=(2, 0))

        if stable:
            right = tk.Frame(body, bg="#FAF8F2", highlightbackground=LINE, highlightthickness=1)
            right.pack(side="right", fill="y", padx=(24, 0))
            tk.Label(right, text="留一重训首选票数", bg="#FAF8F2", fg=INK,
                     font=_font(9, "bold")).pack(anchor="w", padx=12, pady=(7, 3))
            rows = list(stable["vote_counts"].items())
            max_votes = max(v for _, v in rows) if rows else 1
            for candidate_id, count in rows[:5]:
                row = tk.Frame(right, bg="#FAF8F2")
                row.pack(fill="x", padx=12, pady=2)
                tk.Label(row, text=candidate_id, bg="#FAF8F2", fg=INK,
                         font=_font(9, "bold"), width=4, anchor="w").pack(side="left")
                bar = tk.Canvas(row, width=130, height=10, bg="#E8E4DA", highlightthickness=0)
                bar.pack(side="left", padx=(2, 7))
                bar.create_rectangle(0, 0, int(130 * count / max_votes), 10,
                                     fill=GOLD if candidate_id == stable["base_top"] else NAVY_SOFT, outline="")
                tk.Label(row, text=f"{count} 票", bg="#FAF8F2", fg=MUTED,
                         font=_font(8), width=5, anchor="w").pack(side="left")

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    def _export_all(self) -> None:
        if not self.workspace.groups:
            messagebox.showinfo("尚未打开数据", "请先打开包含各组子目录的数据目录。", parent=self)
            return
        key = preset_key_for(self.controls)
        suggested = f"submission_{key}.csv" if key else "submission_custom.csv"
        destination = filedialog.asksaveasfilename(
            parent=self, title="导出整批排序 CSV", defaultextension=".csv",
            initialfile=suggested, filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")],
        )
        if not destination:
            return
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            path, elapsed = self.workspace.export_all_csv(self.controls, destination)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc), parent=self)
            return
        finally:
            self.configure(cursor="")
        self.side_status.configure(text=f"已导出并校验：{path.name}\n{describe_controls(self.controls)} · {elapsed:.2f} 秒")
        messagebox.showinfo(
            "导出成功",
            f"已输出 {len(self.workspace.groups)} 组完整排序，并通过编号完整性校验。\n\n{path}\n\n偏好：{describe_controls(self.controls)}",
            parent=self,
        )

    def _export_current(self) -> None:
        if not self.current_group:
            return
        destination = filedialog.asksaveasfilename(
            parent=self, title="导出当前组排序 CSV", defaultextension=".csv",
            initialfile=f"{self.current_group}_ranking.csv",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")],
        )
        if not destination:
            return
        try:
            path = self.workspace.export_group_csv(self.current_group, self.controls, destination)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc), parent=self)
            return
        messagebox.showinfo("导出成功", f"已输出 {self.current_group} 的完整排序：\n{path}", parent=self)


def smoke_test(
    *,
    data_root: str | Path | None = None,
    model_path: str | Path | None = None,
    stability_path: str | Path | None = None,
    export_path: str | Path | None = None,
) -> dict[str, Any]:
    """Exercise important GUI paths on a real Tk window without mainloop.

    Returns a JSON-serialisable report and never writes into the dataset.
    """
    app = SpsApp(
        data_root=data_root, model_path=model_path,
        stability_path=stability_path, auto_load=True,
    )
    try:
        app.update_idletasks()
        app.update()
        if not app.workspace.groups:
            return {"ok": True, "groups": 0, "note": "no dataset auto-loaded"}
        groups_loaded = len(app.workspace.groups)
        candidate_count = app.workspace.candidate_count
        first_group = app.current_group
        initial_top = app.current_eval["records"][0]["id"]
        app._preset_buttons["composition_focus"].invoke()
        app.update_idletasks()
        app.update()
        composition_top = app.current_eval["records"][0]["id"]
        composition_controls = dict(app.controls.emphasis)
        app._preset_buttons["vivid_color"].invoke()
        app.update_idletasks()
        app.update()
        vivid_top = app.current_eval["records"][0]["id"]
        vivid_controls = dict(app.controls.emphasis)
        for tab in ("decision", "flip", "review"):
            app.tab_buttons[tab].invoke()
            app.update_idletasks()
            app.update()
        app.reset_button.invoke()
        app.update_idletasks()
        app.update()
        # Switch to one more group if available.
        if groups_loaded > 1:
            app.next_group_button.invoke()
            app.update_idletasks()
            app.update()
        exported = None
        if export_path is not None:
            path, elapsed = app.workspace.export_all_csv(SelectionControls.default(), export_path)
            exported = {"path": str(path), "seconds": elapsed}
        return {
            "ok": True,
            "groups": groups_loaded,
            "candidates": candidate_count,
            "stability_report_matched": app.workspace.stability_for(first_group) is not None,
            "first_group": first_group,
            "balanced_top": initial_top,
            "composition_focus_top": composition_top,
            "composition_controls": composition_controls,
            "vivid_color_top": vivid_top,
            "vivid_controls": vivid_controls,
            "window": [app.winfo_width(), app.winfo_height()],
            "active_tab_after": app.active_tab,
            "current_group_after": app.current_group,
            "export": exported,
        }
    finally:
        app.destroy()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sps.gui", description="SPS 智能选片工作台")
    parser.add_argument("--data", default=None, help="组照数据根目录（testA/testB）")
    parser.add_argument("--model", default=None, help="模型 JSON 路径")
    parser.add_argument("--stability", default=None, help="重训稳定性报告 JSON")
    parser.add_argument("--smoke-test", action="store_true", help="自动检查界面并退出")
    parser.add_argument("--export", default=None, help="冒烟检查时导出整批 CSV 的路径")
    parser.add_argument("--smoke-report", default=None, help="把冒烟检查结果 JSON 写入文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.smoke_test:
            report = smoke_test(
                data_root=args.data, model_path=args.model,
                stability_path=args.stability, export_path=args.export,
            )
            payload = json.dumps(report, ensure_ascii=False, indent=2)
            if args.smoke_report:
                destination = Path(args.smoke_report)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(payload, encoding="utf-8")
            print(payload)
            return 0
        app = SpsApp(
            data_root=args.data, model_path=args.model,
            stability_path=args.stability,
        )
        app.mainloop()
        return 0
    except WorkspaceError as exc:
        try:
            messagebox.showerror("启动失败", str(exc))
        except Exception:
            print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
