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
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageOps, ImageTk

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


# Apple-inspired light appearance: cool neutral surfaces, white floating
# cards, continuous-corner silhouettes, restrained shadows and system colour.
BG = "#F5F5F7"
SIDEBAR = "#ECEFF4"
CARD = "#FFFFFF"
INK = "#1D1D1F"
MUTED = "#6E6E73"
TERTIARY = "#86868B"
LINE = "#D2D2D7"
LINE_SOFT = "#E7E8ED"
ACCENT = "#0071E3"
ACCENT_HOVER = "#0077ED"
ACCENT_DARK = "#005BB5"
ACCENT_PALE = "#EAF3FF"
GREEN = "#34C759"
GREEN_TEXT = "#18833B"
GREEN_DARK = "#248A3D"
GREEN_PALE = "#E8F8ED"
ORANGE = "#FF9500"
ORANGE_TEXT = "#9A5B00"
ORANGE_PALE = "#FFF4E0"
RED = "#FF453A"
RED_TEXT = "#C4261D"
RED_PALE = "#FFEAE8"
PINK = "#FF375F"
PURPLE = "#5E5CE6"
SEGMENT_BG = "#E8E8ED"
SLIDER_TROUGH = "#D2D2D7"
SHADOW = "#E4E7EE"
FONT = "Microsoft YaHei UI"
NUM_FONT = "Segoe UI Variable Display"

CARD_W = 174
CARD_H = 196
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


def _rounded_points(x1, y1, x2, y2, radius):
    radius = max(0.0, min(radius, (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    return [
        x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
        x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
        x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1,
    ]


def _round_rect(canvas, x1, y1, x2, y2, radius, *, fill, outline="",
                width=1, tags=()):
    """Smooth rounded rectangle drawn directly on a Tk canvas."""
    return canvas.create_polygon(
        _rounded_points(x1, y1, x2, y2, radius), smooth=True, splinesteps=36,
        fill=fill, outline=outline, width=width, tags=tags,
    )


class RoundedCard(tk.Canvas):
    """A white floating surface with continuous-style corners and soft shadow."""

    SHADOW_EXTENT = 6

    def __init__(self, parent, *, fill=CARD, radius=24, padding=(20, 16),
                 shadow=True, parent_bg=None, outline="", outline_width=1,
                 width=100):
        background = parent_bg or parent.cget("bg")
        super().__init__(parent, bg=background, highlightthickness=0, bd=0,
                         height=80, width=width)
        self.fill = fill
        self.radius = radius
        self.pad_x, self.pad_y = padding
        self.shadow = shadow
        self.outline = outline
        self.outline_width = outline_width
        self.inner = tk.Frame(self, bg=fill)
        self._window = self.create_window(
            self.pad_x, self.pad_y, window=self.inner, anchor="nw",
        )
        self.inner.bind("<Configure>", self._inner_changed)
        self.bind("<Configure>", self._canvas_changed)

    def _inner_changed(self, _event=None):
        wanted = (self.inner.winfo_reqheight() + 2 * self.pad_y
                  + self.SHADOW_EXTENT)
        if int(float(self.cget("height"))) != wanted:
            self.configure(height=wanted)
        self._redraw()

    def _canvas_changed(self, event):
        width = max(1, event.width - 2 * self.pad_x)
        height = max(1, event.height - 2 * self.pad_y - self.SHADOW_EXTENT)
        self.coords(self._window, self.pad_x, self.pad_y)
        self.itemconfigure(self._window, width=width, height=height)
        self._redraw(event.width, event.height)

    def _redraw(self, width=None, height=None):
        width = width or self.winfo_width()
        height = height or self.winfo_height()
        self.delete("card_chrome")
        if width < 8 or height < 8:
            return
        bottom = height - self.SHADOW_EXTENT
        if self.shadow:
            _round_rect(self, 4, 6, width - 3, height - 2, self.radius + 1,
                        fill=SHADOW, tags="card_chrome")
            _round_rect(self, 2, 3, width - 2, height - 4, self.radius,
                        fill="#EEF0F4", tags="card_chrome")
        _round_rect(self, 1, 1, width - 2, bottom, self.radius, fill=self.fill,
                    outline=self.outline, width=self.outline_width,
                    tags="card_chrome")
        self.tag_lower("card_chrome")


class Pill(tk.Canvas):
    """Small capsule label for semantic status badges."""

    def __init__(self, parent, text="", *, fill="#F2F2F7", text_color=MUTED,
                 font=None, padx=10, pady=4, parent_bg=None):
        super().__init__(parent, bg=parent_bg or parent.cget("bg"),
                         highlightthickness=0, bd=0, height=24, width=30)
        self._font = font or _font(8, "bold")
        self._padx, self._pady = padx, pady
        self._text, self._fill, self._text_color = text, fill, text_color
        self.set(text, fill, text_color)

    def set(self, text=None, fill=None, text_color=None, font=None):
        if text is not None:
            self._text = str(text)
        if fill is not None:
            self._fill = fill
        if text_color is not None:
            self._text_color = text_color
        if font is not None:
            self._font = font
        metrics = tkfont.Font(root=self, font=self._font)
        text_w = metrics.measure(self._text)
        text_h = metrics.metrics("linespace")
        width, height = text_w + 2 * self._padx, text_h + 2 * self._pady
        self.configure(width=width, height=height)
        self.delete("all")
        _round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5,
                    height / 2.0, fill=self._fill)
        self.create_text(width / 2.0, height / 2.0, text=self._text,
                         fill=self._text_color, font=self._font)


class PillButton(tk.Canvas):
    """Rounded push button with hover/press feedback and tk Button.invoke()."""

    def __init__(self, parent, text, command, *, fill=ACCENT,
                 text_color="#FFFFFF", hover_fill=None, font=None,
                 radius=14, padx=16, pady=8, width=None, height=None,
                 outline="", parent_bg=None, shadow=False):
        self._font = font or _font(10, "bold")
        metrics = tkfont.Font(root=parent, font=self._font)
        text_w = metrics.measure(text)
        text_h = metrics.metrics("linespace")
        height = height or (text_h + 2 * pady)
        width = width or (text_w + 2 * padx)
        super().__init__(parent, width=width, height=height,
                         bg=parent_bg or parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2", takefocus=1)
        self._command = command
        self._text = text
        self._fill = fill
        self._text_color = text_color
        self._hover_fill = hover_fill or fill
        self._normal_fill = fill
        self._normal_hover = self._hover_fill
        self._radius = radius
        self._outline = outline
        self._shadow = shadow
        self._hovered = False
        self._enabled = True
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._on_click)
        self.bind("<Return>", lambda _e: self.invoke())
        self.bind("<space>", lambda _e: self.invoke())

    def invoke(self):
        if self._enabled and self._command is not None:
            return self._command()
        return None

    def set_style(self, *, fill=None, text_color=None, hover_fill=None,
                  outline=None, enabled=None):
        if fill is not None:
            self._normal_fill = fill
        if text_color is not None:
            self._text_color = text_color
        if hover_fill is not None:
            self._normal_hover = hover_fill
        elif fill is not None:
            self._normal_hover = fill
        if outline is not None:
            self._outline = outline
        if enabled is not None:
            self._enabled = bool(enabled)
        self._hovered = False
        self._redraw()

    def _on_enter(self, _event=None):
        self._hovered = True
        self._redraw()

    def _on_leave(self, _event=None):
        self._hovered = False
        self._redraw()

    def _on_click(self, event):
        # A press released inside the widget invokes it, like a native button.
        if 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
            self.invoke()

    def _redraw(self):
        width = max(self.winfo_width(), int(float(self.cget("width"))))
        height = max(self.winfo_height(), int(float(self.cget("height"))))
        self.delete("all")
        background = self.cget("bg")
        if self._shadow:
            _round_rect(self, 2, 4, width - 2, height - 1, self._radius,
                        fill="#DDE3EF")
        if self._hovered and self._enabled:
            current_fill = self._normal_hover
        else:
            current_fill = self._normal_fill
        if not self._enabled:
            current_fill, text_color = "#D9D9DE", "#98989D"
        else:
            text_color = self._text_color
        _round_rect(self, 0.5, 0.5, width - 0.5,
                    height - (4 if self._shadow else 0.5), self._radius,
                    fill=current_fill, outline=self._outline,
                    width=1 if self._outline else 0)
        self.create_text(width / 2.0, (height - (4 if self._shadow else 0)) / 2.0,
                         text=self._text, fill=text_color, font=self._font)


class AppleSlider(tk.Canvas):
    """Minimal system-style slider with a circular white thumb and blue fill."""

    def __init__(self, parent, name, variable, command, *, minimum=MIN_EMPHASIS,
                 maximum=MAX_EMPHASIS, width=270, height=30, parent_bg=None):
        super().__init__(parent, width=width, height=height,
                         bg=parent_bg or parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2", takefocus=1)
        self._name = name
        self._variable = variable
        self._command = command
        self._min, self._max = float(minimum), float(maximum)
        self._value = float(variable.get())
        self._pad = 10.0
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", self._on_pointer)
        self.bind("<B1-Motion>", self._on_pointer)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Left>", lambda _e: self.step(-0.05))
        self.bind("<Right>", lambda _e: self.step(0.05))

    def _x_for(self, value):
        width = max(self.winfo_width(), int(float(self.cget("width"))))
        self._pad = 10.0
        return self._pad + (value - self._min) / (self._max - self._min) * (width - 2 * self._pad)

    def set_value(self, value, *, notify=False):
        value = round(max(self._min, min(self._max, float(value))) / 0.05) * 0.05
        value = round(value, 2)
        self._value = value
        if abs(float(self._variable.get()) - value) > 1e-9:
            self._variable.set(value)
        self._redraw()
        if notify and self._command is not None:
            self._command(self._name, value)

    def step(self, delta):
        self.set_value(self._value + delta, notify=True)
        return "break"

    def _on_pointer(self, event):
        width = max(self.winfo_width(), int(float(self.cget("width"))))
        x = max(self._pad, min(width - self._pad, event.x))
        raw = self._min + (x - self._pad) / (width - 2 * self._pad) * (self._max - self._min)
        self.set_value(raw, notify=True)

    def _on_release(self, _event):
        self.focus_set()

    def _redraw(self):
        width = max(self.winfo_width(), int(float(self.cget("width"))))
        height = max(self.winfo_height(), int(float(self.cget("height"))))
        self.delete("all")
        cy = height / 2.0
        x0, x1 = self._pad, width - self._pad
        _round_rect(self, x0, cy - 2.0, x1, cy + 2.0, 2.0, fill=SLIDER_TROUGH)
        zero_x = self._x_for(0.0)
        knob_x = self._x_for(self._value)
        if abs(knob_x - zero_x) > 1.2:
            left, right = sorted((zero_x, knob_x))
            fill = ACCENT if self._value >= 0 else PINK
            _round_rect(self, left, cy - 2.0, right, cy + 2.0, 2.0, fill=fill)
        # Soft drop shadow under the white thumb, then the thumb itself.
        self.create_oval(knob_x - 10, cy - 8, knob_x + 10, cy + 12,
                         fill="#D6D8DF", outline="")
        self.create_oval(knob_x - 9, cy - 9, knob_x + 9, cy + 9,
                         fill="#FFFFFF", outline="#D2D2D7", width=1)


class SlimScrollbar(tk.Canvas):
    """Overlay-style rounded scrollbar that hides itself when content fits."""

    def __init__(self, parent, command, *, width=13, parent_bg=BG):
        super().__init__(parent, width=width, bg=parent_bg, highlightthickness=0,
                         bd=0, cursor="arrow")
        self._command = command
        self._first, self._last = 0.0, 1.0
        self._hover = False
        self._drag_start_y = 0.0
        self._drag_start_first = 0.0
        self._dragging = False
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set(self, first, last):
        self._first, self._last = float(first), float(last)
        self._redraw()

    def _metrics(self):
        height = self.winfo_height()
        pad = 5.0
        track = max(1.0, height - 2 * pad)
        span = max(0.0, self._last - self._first)
        thumb = max(30.0, min(track, span * track))
        travel = max(1.0, track - thumb)
        top = pad + self._first * track
        return height, pad, track, span, thumb, travel, top

    def _redraw(self):
        self.delete("all")
        height = self.winfo_height()
        if height < 30 or self._last - self._first >= 0.999:
            return
        _h, _pad, _track, _span, thumb, _travel, top = self._metrics()
        middle = self.winfo_width() / 2.0
        color = "#8E8E93" if self._hover or self._dragging else "#C1C1C6"
        _round_rect(self, middle - 2.75, top, middle + 2.75, top + thumb, 2.75, fill=color)

    def _on_enter(self, _event=None):
        self._hover = True
        self._redraw()

    def _on_leave(self, _event=None):
        if not self._dragging:
            self._hover = False
            self._redraw()

    def _on_press(self, event):
        if self._last - self._first >= 0.999:
            return
        height, pad, track, span, thumb, travel, top = self._metrics()
        self._dragging = True
        self.configure(cursor="sb_v_double_arrow")
        if not (top <= event.y <= top + thumb):
            # Clicking (or tapping) the track centers the thumb there.
            where = max(0.0, min(1.0, (event.y - pad - thumb / 2.0) / travel))
            first = where * (1.0 - span)
            self._command("moveto", first)
        self._drag_start_y = float(event.y)
        self._drag_start_first = self._first
        self._redraw()

    def _on_drag(self, event):
        if not self._dragging:
            return
        height, pad, track, span, thumb, travel, top = self._metrics()
        delta = (float(event.y) - self._drag_start_y) / travel * (1.0 - span)
        first = max(0.0, min(1.0 - span, self._drag_start_first + delta))
        self._command("moveto", first)

    def _on_release(self, _event=None):
        self._dragging = False
        self.configure(cursor="arrow")
        self._redraw()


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
        # Keep the six-column gallery and the full control stack legible; this
        # is also a hard lower bound for accidental or automated shrinking.
        self.minsize(min(1456, width), min(930, height))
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
        self._preset_buttons: dict[str, PillButton] = {}
        self._pending_rescore: str | None = None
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
            "SPS.TCombobox", fieldbackground="#FFFFFF", background="#FFFFFF",
            foreground=INK, arrowcolor=MUTED, bordercolor=LINE,
            lightcolor=LINE, darkcolor=LINE, padding=6,
            selectbackground="#FFFFFF", selectforeground=INK,
        )
        style.map(
            "SPS.TCombobox",
            fieldbackground=[("readonly", "#FFFFFF")],
            foreground=[("readonly", INK)],
            selectbackground=[("readonly", "#FFFFFF")],
            selectforeground=[("readonly", INK)],
        )

    def _button(
        self, parent, text: str, command, *, bg: str, fg: str,
        hover: str | None = None, size: int = 10, bold: bool = True,
        padx: int = 12, pady: int = 7, **kwargs,
    ) -> PillButton:
        """Compatibility wrapper returning an Apple-style capsule button."""
        parent_bg = kwargs.pop("parent_bg", None) or parent.cget("bg")
        radius = kwargs.pop("radius", 15)
        outline = kwargs.pop("outline", "")
        shadow = kwargs.pop("shadow", False)
        return PillButton(
            parent, text, command, fill=bg, text_color=fg,
            hover_fill=hover or bg, font=_font(size, "bold" if bold else "normal"),
            radius=radius, padx=padx, pady=pady, parent_bg=parent_bg,
            outline=outline, shadow=shadow, **kwargs,
        )

    # ------------------------------------------------------------------ #
    # Chrome: header, sidebar, main skeleton
    # ------------------------------------------------------------------ #
    def _build_header(self) -> None:
        header = tk.Frame(self, bg=BG, height=82)
        header.pack(fill="x")
        header.pack_propagate(False)
        left = tk.Frame(header, bg=BG)
        left.pack(side="left", padx=26, pady=8)
        icon = asset_path("app_icon.png")
        if icon:
            self._brand_icon = ImageTk.PhotoImage(
                Image.open(icon).convert("RGBA").resize((42, 42), Image.Resampling.LANCZOS)
            )
            tk.Label(left, image=self._brand_icon, bg=BG, bd=0).pack(side="left", padx=(0, 12))
        title_box = tk.Frame(left, bg=BG)
        title_box.pack(side="left")
        tk.Label(title_box, text="SPS  智能选片", bg=BG, fg=INK,
                 font=_font(18, "bold", NUM_FONT)).pack(anchor="w")
        tk.Label(title_box, text="让每一张好照片，都被公平地看见",
                 bg=BG, fg=MUTED, font=_font(9)).pack(anchor="w", pady=(0, 0))
        right = tk.Frame(header, bg=BG)
        right.pack(side="right", padx=26)
        feature_count = len(self.workspace.model.feature_names)
        Pill(right, "●  离线模型已加载", fill=GREEN_PALE, text_color=GREEN_TEXT,
             parent_bg=BG, padx=11, pady=5).pack(side="right", padx=(12, 0))
        tk.Label(right, text=f"偏好排序器  ·  {feature_count} 维特征  ·  {feature_count} 个可学习权重",
                 bg=BG, fg=MUTED, font=_font(9)).pack(side="right")
        tk.Frame(self, bg=LINE_SOFT, height=1).pack(fill="x")

    def _section_label(self, parent, zh: str, en: str) -> None:
        row = tk.Frame(parent, bg=SIDEBAR)
        row.pack(fill="x", padx=24, pady=(16, 8))
        tk.Label(row, text=zh, bg=SIDEBAR, fg=INK,
                 font=_font(12, "bold")).pack(side="left")
        tk.Label(row, text="  " + en, bg=SIDEBAR, fg=TERTIARY,
                 font=_font(8, "bold")).pack(side="left", pady=(4, 0))

    def _build_sidebar(self, body: tk.Frame) -> None:
        side = tk.Frame(body, bg=SIDEBAR, width=310)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.sidebar = side
        self._slider_widgets: dict[str, AppleSlider] = {}

        # Bottom actions are packed first so they stay visible.
        bottom = tk.Frame(side, bg=SIDEBAR)
        bottom.pack(side="bottom", fill="x", padx=24, pady=(8, 18))
        self.export_all_button = self._button(
            bottom, "导出整批排序 CSV", self._export_all, bg=ACCENT, fg="#FFFFFF",
            hover=ACCENT_HOVER, padx=12, pady=9, shadow=True, size=10,
        )
        self.export_all_button.pack(fill="x")
        self.export_one_button = self._button(
            bottom, "导出当前组 CSV", self._export_current,
            bg="#FFFFFF", fg=INK, hover="#F7F8FB", size=9, pady=7,
            outline=LINE,
        )
        self.export_one_button.pack(fill="x", pady=(8, 0))
        self.side_status = tk.Label(
            bottom, text="", bg=SIDEBAR, fg=MUTED, font=_font(8),
            wraplength=262, justify="left", anchor="w",
        )
        self.side_status.pack(fill="x", pady=(9, 0))

        # Data selection.
        self._section_label(side, "数据", "DATASET")
        self.open_button = self._button(
            side, "打开组照目录…", self._choose_root, bg=ACCENT, fg="#FFFFFF",
            hover=ACCENT_HOVER, padx=12, pady=8, shadow=True,
        )
        self.open_button.pack(fill="x", padx=24)
        self.dataset_name = tk.Label(
            side, text="尚未载入", bg=SIDEBAR, fg=INK,
            font=_font(11, "bold"), anchor="w",
        )
        self.dataset_name.pack(fill="x", padx=24, pady=(10, 0))
        self.dataset_meta = tk.Label(
            side, text="", bg=SIDEBAR, fg=MUTED, font=_font(8),
            anchor="w", justify="left", wraplength=262,
        )
        self.dataset_meta.pack(fill="x", padx=24, pady=(2, 0))
        group_row = tk.Frame(side, bg=SIDEBAR)
        group_row.pack(fill="x", padx=24, pady=(10, 0))
        self.prev_group_button = self._button(
            group_row, "‹", lambda: self._step_group(-1), bg="#FFFFFF",
            fg=INK, hover="#F7F8FB", size=13, padx=9, pady=3,
            outline=LINE, radius=12,
        )
        self.prev_group_button.pack(side="left")
        self.group_var = tk.StringVar()
        self.group_combo = ttk.Combobox(
            group_row, textvariable=self.group_var, state="readonly",
            style="SPS.TCombobox", width=15, font=_font(10, "bold"),
        )
        self.group_combo.pack(side="left", fill="x", expand=True, padx=6)
        self.group_combo.bind("<<ComboboxSelected>>", self._on_group_combo)
        self.next_group_button = self._button(
            group_row, "›", lambda: self._step_group(1), bg="#FFFFFF",
            fg=INK, hover="#F7F8FB", size=13, padx=9, pady=3,
            outline=LINE, radius=12,
        )
        self.next_group_button.pack(side="right")

        # Preference controls.
        self._section_label(side, "偏好控制", "CONTROLS")
        preset_grid = tk.Frame(side, bg=SIDEBAR)
        preset_grid.pack(fill="x", padx=24)
        short_labels = {
            "balanced": "均衡默认", "detail_focus": "清晰细节",
            "composition_focus": "构图平衡", "vivid_color": "明艳色彩",
        }
        for index, key in enumerate(("balanced", "detail_focus", "composition_focus", "vivid_color")):
            button = self._button(
                preset_grid, short_labels[key], lambda k=key: self._apply_preset(k),
                bg="#FFFFFF", fg=INK, hover="#F7F8FB", size=9,
                padx=6, pady=5, radius=12,
            )
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=3, pady=3)
            self._preset_buttons[key] = button
        preset_grid.grid_columnconfigure(0, weight=1)
        preset_grid.grid_columnconfigure(1, weight=1)

        sliders = tk.Frame(side, bg=SIDEBAR)
        sliders.pack(fill="x", padx=24, pady=(8, 0))
        for name in CONTROL_ORDER:
            block = tk.Frame(sliders, bg=SIDEBAR)
            block.pack(fill="x", pady=(3, 0))
            head = tk.Frame(block, bg=SIDEBAR)
            head.pack(fill="x")
            tk.Label(head, text=CONTROL_LABELS[name], bg=SIDEBAR, fg=INK,
                     font=_font(9, "bold")).pack(side="left")
            value_label = tk.Label(head, text="×1.00", bg=SIDEBAR, fg=ACCENT_DARK,
                                   font=_font(9, "bold"))
            value_label.pack(side="right")
            self._slider_value_labels[name] = value_label
            variable = tk.DoubleVar(value=1.0)
            self._slider_vars[name] = variable
            slider = AppleSlider(
                block, name, variable, self._on_slider_changed, width=262,
                parent_bg=SIDEBAR,
            )
            slider.pack(fill="x", pady=(0, 0))
            self._slider_widgets[name] = slider
        tk.Label(
            sliders, text="1 默认   ·   0 关闭   ·   负值反转",
            bg=SIDEBAR, fg=MUTED, font=_font(8), anchor="w",
        ).pack(fill="x", pady=(4, 0))
        self.reset_button = self._button(
            side, "恢复训练默认", self._reset_controls, bg="#E1E6EF",
            fg=ACCENT_DARK, hover="#D7DFEB", size=9, pady=6, radius=12,
        )
        self.reset_button.pack(fill="x", padx=24, pady=(7, 0))

    def _build_main(self, body: tk.Frame) -> None:
        self.main_shell = tk.Frame(body, bg=BG)
        self.main_shell.pack(side="left", fill="both", expand=True)
        self.main_scroll = SlimScrollbar(
            self.main_shell, self._on_scrollbar_command, width=13, parent_bg=BG,
        )
        self.main_scroll.pack(side="right", fill="y", padx=(0, 4), pady=8)
        self.main_canvas = tk.Canvas(
            self.main_shell, bg=BG, highlightthickness=0, bd=0,
            yscrollincrement=38, yscrollcommand=self.main_scroll.set,
        )
        self.main_canvas.pack(side="left", fill="both", expand=True)
        main = tk.Frame(self.main_canvas, bg=BG)
        self.main = main
        self._main_window = self.main_canvas.create_window(
            (0, 0), window=main, anchor="nw", width=1000, height=900,
        )
        self.main_canvas.bind("<Configure>", self._on_main_canvas_configure)
        main.bind("<Configure>", lambda _e: self._sync_main_scroll())
        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", padx=26, pady=(10, 0))
        self.group_title = tk.Label(header, text="智能选片", bg=BG, fg=INK,
                                    font=_font(23, "bold", NUM_FONT))
        self.group_title.pack(side="left")
        self.group_subtitle = tk.Label(header, text="请选择组照目录", bg=BG, fg=MUTED,
                                       font=_font(9))
        self.group_subtitle.pack(side="left", padx=(13, 0), pady=(9, 0))
        self.control_badge = Pill(
            header, "预设：均衡（训练默认）", fill=ACCENT_PALE, text_color=ACCENT_DARK,
            parent_bg=BG, padx=12, pady=5,
        )
        self.control_badge.pack(side="right", pady=(4, 0))

        # Result summary: a floating white card with restrained depth.
        self.summary = RoundedCard(
            main, fill=CARD, radius=26, padding=(22, 14), parent_bg=BG, shadow=True,
        )
        self.summary.pack(fill="x", padx=26, pady=(8, 0))
        surface = self.summary.inner
        top_box = tk.Frame(surface, bg=CARD)
        top_box.pack(side="left", padx=(0, 22), pady=1)
        tk.Label(top_box, text="系统首选  ·  TOP PICK", bg=CARD, fg=MUTED,
                 font=_font(8, "bold")).pack(anchor="w")
        self.top_id_label = tk.Label(top_box, text="—", bg=CARD, fg=ACCENT,
                                     font=_font(40, "bold", NUM_FONT))
        self.top_id_label.pack(anchor="w", pady=(0, 0))
        tk.Frame(surface, bg=LINE_SOFT, width=1).pack(side="left", fill="y", pady=8)
        info = tk.Frame(surface, bg=CARD)
        info.pack(side="left", fill="both", expand=True, padx=(22, 0), pady=(1, 1))
        self.lead_label = tk.Label(info, text="等待分析…", bg=CARD, fg=INK,
                                   font=_font(15, "bold"), anchor="w")
        self.lead_label.pack(fill="x")
        self.margin_detail = tk.Label(info, text="", bg=CARD, fg=MUTED,
                                      font=_font(9), anchor="w")
        self.margin_detail.pack(fill="x", pady=(4, 8))
        badges = tk.Frame(info, bg=CARD)
        badges.pack(fill="x")
        self.margin_badge = Pill(badges, "分差提示", fill="#F2F2F7", text_color=MUTED, parent_bg=CARD)
        self.margin_badge.pack(side="left")
        self.stability_badge = Pill(badges, "重训共识", fill="#F2F2F7", text_color=MUTED, parent_bg=CARD)
        self.stability_badge.pack(side="left", padx=(8, 0))
        self.review_badge = Pill(badges, "提示", fill=GREEN_PALE, text_color=GREEN_TEXT, parent_bg=CARD)
        self.review_badge.pack(side="left", padx=(8, 0))

        # Candidate gallery.
        gallery_head = tk.Frame(main, bg=BG)
        gallery_head.pack(fill="x", padx=28, pady=(10, 4))
        tk.Label(gallery_head, text="候选排名", bg=BG, fg=INK, font=_font(13, "bold")).pack(side="left")
        tk.Label(gallery_head, text="点击卡片查看详情   ·   蓝框为首选，靛框为当前查看",
                 bg=BG, fg=TERTIARY, font=_font(8)).pack(side="right", pady=(3, 0))
        self.gallery_canvas = tk.Canvas(main, bg=BG, highlightthickness=0, height=CARD_H)
        self.gallery_canvas.pack(fill="x", padx=26)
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
        tabs.pack(fill="x", padx=26, pady=(6, 0))
        self.tab_buttons: dict[str, PillButton] = {}
        for key, text in (
            ("decision", "① 决策卡"),
            ("flip", "② 可控翻转"),
            ("review", "③ 复核与稳健性"),
        ):
            button = self._button(
                tabs, text, lambda k=key: self._set_tab(k), bg=SEGMENT_BG, fg=INK,
                hover="#DEDFE5", size=9, padx=13, pady=6, radius=15,
            )
            button.pack(side="left", padx=(0, 7))
            self.tab_buttons[key] = button
        self.detail_card = RoundedCard(
            main, fill=CARD, radius=24, padding=(8, 6), parent_bg=BG, shadow=True,
        )
        self.detail_card.pack(fill="both", expand=True, padx=26, pady=(6, 1))
        self.detail_frame = self.detail_card.inner
        self.status_label = tk.Label(main, text="", bg=BG, fg=MUTED,
                                     font=_font(8), anchor="w")
        self.status_label.pack(fill="x", padx=28, pady=(1, 5))
        self._refresh_tab_buttons()
        self.bind_all("<MouseWheel>", self._on_global_wheel, add="+")
        self.bind_all("<Button-4>", lambda e: self._on_global_wheel(e, linux_delta=-1), add="+")
        self.bind_all("<Button-5>", lambda e: self._on_global_wheel(e, linux_delta=1), add="+")
        self.after_idle(self._sync_main_scroll)

    # ------------------------------------------------------------------ #
    # Scrollable main workspace (detail panel never gets cut off)
    # ------------------------------------------------------------------ #
    def _on_scrollbar_command(self, action: str, *args) -> None:
        if action == "moveto":
            self.main_canvas.yview_moveto(float(args[0]))
        elif action == "scroll":
            self.main_canvas.yview_scroll(int(args[0]), args[1])

    def _on_main_canvas_configure(self, event) -> None:
        self.main_canvas.itemconfigure(self._main_window, width=max(1, event.width))
        self._sync_main_scroll()

    def _sync_main_scroll(self) -> None:
        """Keep inner page at least viewport height; expose a slim scrollbar on overflow."""
        if not hasattr(self, "main_canvas") or not self.main_canvas.winfo_exists():
            return
        viewport_w = max(1, self.main_canvas.winfo_width())
        viewport_h = max(1, self.main_canvas.winfo_height())
        requested_h = self.main.winfo_reqheight()
        # A one-pixel rounding difference must not make a full-size scrollbar
        # appear or allow the page to jiggle; real overflow is much larger.
        content_h = viewport_h if requested_h <= viewport_h + 4 else requested_h
        try:
            current_h = int(float(self.main_canvas.itemcget(self._main_window, "height") or 0))
        except (tk.TclError, ValueError):
            current_h = 0
        if current_h != content_h:
            self.main_canvas.itemconfigure(self._main_window, height=content_h)
        self.main_canvas.configure(scrollregion=(0, 0, viewport_w, content_h))
        first, last = self.main_canvas.yview()
        self.main_scroll.set(first, last)

    @staticmethod
    def _is_descendant(widget, ancestor) -> bool:
        current = widget
        while current is not None:
            if current == ancestor:
                return True
            current = getattr(current, "master", None)
        return False

    def _on_global_wheel(self, event, linux_delta: int | None = None):
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except Exception:
            widget = None
        if widget is None or not self._is_descendant(widget, self.main_canvas):
            return None
        if linux_delta is not None:
            steps = linux_delta
        else:
            delta = getattr(event, "delta", 0)
            steps = -int(delta / 120) if delta else 0
            if steps == 0 and delta:
                steps = -1 if delta > 0 else 1
        if steps:
            self.main_canvas.yview_scroll(steps, "units")
        return "break"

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
        if hasattr(self, "main_canvas"):
            self.main_canvas.yview_moveto(0.0)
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
    def _on_slider_changed(self, name: str, value: float) -> None:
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
        for key, var in self._slider_vars.items():
            value = float(controls.emphasis[key])
            var.set(value)
            self._slider_widgets[key].set_value(value, notify=False)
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
            label.configure(
                text=f"×{value:.2f}",
                fg=PINK if value < 0 else (MUTED if value == 0 else ACCENT_DARK),
            )
        for preset, button in self._preset_buttons.items():
            active = preset == key
            button.set_style(
                fill=ACCENT if active else "#FFFFFF",
                text_color="#FFFFFF" if active else INK,
                hover_fill=ACCENT_HOVER if active else "#F7F8FB",
            )
        self.control_badge.set(
            text=describe_controls(self.controls), fill=ACCENT_PALE,
            text_color=ACCENT_DARK,
        )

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
            # A rounded thumbnail on a dark photo-well, like a Photos tile.
            canvas = Image.new("RGB", (width, height), CARD)
            mask = Image.new("L", (width, height), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), radius=11, fill=255)
            photo = Image.new("RGB", (width, height), "#1D1D1F")
            photo.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
            canvas.paste(photo, (0, 0), mask)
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
            card = tk.Canvas(
                self.gallery_inner, bg=BG, width=CARD_W, height=CARD_H,
                highlightthickness=0, bd=0, cursor="hand2",
            )
            card.grid(row=row, column=col, padx=CARD_GAP // 2, pady=(0, CARD_GAP), sticky="nw")
            self._cards[record["id"]] = card
            self._draw_gallery_card(card, record)
            card.bind("<Button-1>", lambda _e, cid=record["id"]: self._select_candidate(cid))
        rows = (len(records) + GALLERY_COLS - 1) // GALLERY_COLS
        height = rows * CARD_H + max(0, rows - 1) * CARD_GAP
        self.gallery_canvas.configure(height=height, scrollregion=(0, 0, 0, height))

    def _draw_gallery_card(self, card: tk.Canvas, record: dict[str, Any]) -> None:
        """Paint one macOS-style white photo tile directly on its canvas."""
        card.delete("all")
        width, height = CARD_W, CARD_H
        is_top = record["rank"] == 1
        selected = record["id"] == self.selected_id
        bottom = height - 7
        # Gentle layered shadow.
        _round_rect(card, 4, 7, width - 4, height - 1, 21, fill="#E3E6ED")
        _round_rect(card, 2, 4, width - 2, height - 4, 20, fill="#EEF0F4")
        if is_top:
            border, border_width, fill = ACCENT, 2, CARD
        elif selected:
            border, border_width, fill = PURPLE, 2, "#FAF9FF"
        else:
            border, border_width, fill = "#E5E6EC", 1, CARD
        _round_rect(card, 1.5, 1.5, width - 1.5, bottom, 19,
                    fill=fill, outline=border, width=border_width)
        photo = self._photo(record["path"], 144, 92)
        card.image_ref = photo
        card.create_image(width / 2, 36, anchor="n", image=photo)
        if is_top:
            label = "NO.1  首选"
            font = _font(8, "bold")
            text_w = tkfont.Font(root=card, font=font).measure(label)
            _round_rect(card, 12, 10, 12 + text_w + 14, 28, 9, fill=ACCENT)
            card.create_text(12 + (text_w + 14) / 2, 19, text=label,
                             fill="#FFFFFF", font=font)
            score_color = ACCENT_DARK
        else:
            card.create_text(14, 19, anchor="w", text=f"NO.{record['rank']}",
                             fill=PURPLE if selected else TERTIARY, font=_font(8, "bold"))
            score_color = MUTED
        card.create_text(width - 13, 19, anchor="e", text=f"{record['score']:+.3f}",
                         fill=score_color, font=_font(9, "bold"))
        card.create_text(14, 149, anchor="w", text=record["name"],
                         fill=INK, font=_font(12, "bold"))
        if is_top:
            card.create_text(width - 13, 151, anchor="e", text="最佳",
                             fill=ACCENT, font=_font(8, "bold"))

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
            self._draw_gallery_card(card, record)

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
            "narrow": ("分差较小 · 建议复核", ORANGE_PALE, ORANGE_TEXT),
            "moderate": ("分差中等", "#EEF0FF", PURPLE),
            "clear": ("分差清晰", GREEN_PALE, GREEN_TEXT),
            "single_candidate": ("单候选", "#F2F2F7", MUTED),
        }
        margin_text, margin_bg, margin_fg = margin_styles.get(
            card["margin_level"], ("分差提示", "#F2F2F7", MUTED),
        )
        self.margin_badge.set(text=margin_text, fill=margin_bg, text_color=margin_fg)
        stable = evaluated.get("stability")
        if stable is None:
            self.stability_badge.set(text="重训报告未匹配", fill="#F2F2F7", text_color=MUTED)
        else:
            styles = {
                "high": (GREEN_PALE, GREEN_TEXT),
                "medium": (ORANGE_PALE, ORANGE_TEXT),
                "low": (RED_PALE, RED_TEXT),
            }
            bg, fg = styles[stable["stability_level"]]
            level_zh = {"high": "高", "medium": "中", "low": "低"}[stable["stability_level"]]
            consensus_label = "重训共识" if self.controls.is_default() else "默认首选共识"
            self.stability_badge.set(
                text=f"{consensus_label} {stable['base_top_support']}/{stable['refits']} · {level_zh}",
                fill=bg, text_color=fg,
            )
        if evaluated["review_recommended"]:
            text = "建议人工复核"
            if "相对分差较小" in evaluated["review_reasons"] and "重训共识未达高" in evaluated["review_reasons"]:
                text = "两路提示 · 建议复核"
            self.review_badge.set(text=text, fill=ORANGE_PALE, text_color=ORANGE_TEXT)
        else:
            passed = "两路提示均通过" if self.controls.is_default() else "当前分差未触发复核"
            self.review_badge.set(text=passed, fill=GREEN_PALE, text_color=GREEN_TEXT)
        self._refresh_tab_buttons()
        self._render_detail()
        self.after_idle(self._sync_main_scroll)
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
        self.after_idle(self._sync_main_scroll)

    def _refresh_tab_buttons(self) -> None:
        for key, button in self.tab_buttons.items():
            active = key == self.active_tab
            button.set_style(
                fill=ACCENT if active else SEGMENT_BG,
                text_color="#FFFFFF" if active else INK,
                hover_fill=ACCENT_HOVER if active else "#DEDFE5",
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
            color = ACCENT_DARK
        else:
            text = (
                f"当前查看：第 {selected['rank']} 名 {selected['name']}  ｜  "
                f"得分 {selected['score']:+.3f}，比首选低 {top['score'] - selected['score']:.3f} 分"
            )
            color = PURPLE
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
            canvas = tk.Canvas(row, width=300, height=14, bg=CARD, highlightthickness=0)
            canvas.pack(side="left", padx=(4, 10))
            _round_rect(canvas, 0, 2, 300, 12, 5, fill="#E5E5EA")
            canvas.create_line(150, 1, 150, 13, fill="#C7C7CC")
            delta = item["advantage_vs_runner"]
            extent = int(abs(delta) / max_abs * 144)
            if delta > 0:
                _round_rect(canvas, 150, 2, 150 + extent, 12, 5, fill=ACCENT)
            elif delta < 0:
                _round_rect(canvas, 150 - extent, 2, 150, 12, 5, fill=PINK)
            color = ACCENT_DARK if delta > 0 else (RED_TEXT if delta < 0 else MUTED)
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
            row = tk.Frame(box, bg="#F7F7FA")
            row.pack(fill="x", pady=3)
            tk.Label(row, text=CONTROL_LABELS[name], bg="#F7F7FA", fg=INK,
                     font=_font(9, "bold"), width=14, anchor="w").pack(side="left", padx=(12, 4), pady=5)
            current = item["current_factor"]
            factor_color = PINK if current < 0 else (MUTED if current == 0 else ACCENT_DARK)
            tk.Label(row, text=f"当前 ×{current:.2f}", bg="#F7F7FA", fg=factor_color,
                     font=_font(9, "bold"), width=11, anchor="w").pack(side="left")
            if not item["available"]:
                tk.Label(row, text="当前系数 ≤ 0，贡献消失或反向，不做比例外推；可直接拖动滑杆观察实际重排。",
                         bg="#F7F7FA", fg=MUTED, font=_font(8), anchor="w").pack(side="left", padx=(4, 6))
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
            tk.Label(row, text="    ｜    ".join(parts), bg="#F7F7FA", fg="#3A3A3C",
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
            verdict, color, bg = "建议人工复核", ORANGE_TEXT, ORANGE_PALE
            why = "触发原因：" + "、".join(evaluated["review_reasons"])
        else:
            if self.controls.is_default():
                verdict, color, bg = "两路提示均通过", GREEN_TEXT, GREEN_PALE
                why = "相对分差清晰，且重训共识达到高等级。"
            else:
                verdict, color, bg = "当前偏好下分差未触发复核", GREEN_TEXT, GREEN_PALE
                why = "当前为可控偏好；重训报告仅针对训练默认首选，不套用于受控后的新首选。"
        Pill(left, verdict, fill=bg, text_color=color, font=_font(10, "bold"),
             padx=12, pady=5, parent_bg=CARD).pack(anchor="w")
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
            right_card = RoundedCard(
                body, fill="#F7F7FA", radius=18, padding=(14, 8), shadow=False,
                parent_bg=CARD, width=260,
            )
            right_card.pack(side="right", fill="y", padx=(24, 0))
            right = right_card.inner
            tk.Label(right, text="留一重训首选票数", bg="#F7F7FA", fg=INK,
                     font=_font(9, "bold")).pack(anchor="w", padx=2, pady=(2, 5))
            rows = list(stable["vote_counts"].items())
            max_votes = max(v for _, v in rows) if rows else 1
            for candidate_id, count in rows[:5]:
                row = tk.Frame(right, bg="#F7F7FA")
                row.pack(fill="x", padx=2, pady=2)
                tk.Label(row, text=candidate_id, bg="#F7F7FA", fg=INK,
                         font=_font(9, "bold"), width=4, anchor="w").pack(side="left")
                bar = tk.Canvas(row, width=130, height=10, bg="#F7F7FA", highlightthickness=0)
                bar.pack(side="left", padx=(2, 7))
                _round_rect(bar, 0, 0, 130, 10, 5, fill="#E3E3E8")
                _round_rect(bar, 0, 0, max(10, 130 * count / max_votes), 10, 5,
                            fill=ACCENT if candidate_id == stable["base_top"] else "#AEAEB2")
                tk.Label(row, text=f"{count} 票", bg="#F7F7FA", fg=MUTED,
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
        initial_scroll_span = app.main_scroll._last - app.main_scroll._first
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
        # Exercise the custom canvas slider callback exactly as a drag would.
        app._slider_widgets["detail"].set_value(1.5, notify=True)
        app.update_idletasks()
        app.update()
        slider_controls = dict(app.controls.emphasis)
        app.reset_button.invoke()
        app.update_idletasks()
        app.update()
        # Switch to one more group if available.
        if groups_loaded > 1:
            app.next_group_button.invoke()
            app.update_idletasks()
            app.update()
            app._sync_main_scroll()
            app.update_idletasks()
            app.update()
        canvas = app.main_canvas
        status_bottom = app.status_label.winfo_rooty() + app.status_label.winfo_height()
        canvas_bottom = canvas.winfo_rooty() + canvas.winfo_height()
        scroll_info = {
            "group": app.current_group,
            "viewport_height": canvas.winfo_height(),
            "content_height": float(canvas.itemcget(app._main_window, "height")),
            "top_last": app.main_canvas.yview()[1],
            "top_status_visible": status_bottom <= canvas_bottom + 1,
        }
        app.main_canvas.yview_moveto(1.0)
        app.update_idletasks()
        app.update()
        status_bottom = app.status_label.winfo_rooty() + app.status_label.winfo_height()
        canvas_bottom = canvas.winfo_rooty() + canvas.winfo_height()
        scroll_info.update({
            "bottom_last": app.main_canvas.yview()[1],
            "bottom_status_visible": status_bottom <= canvas_bottom + 1,
        })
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
            "slider_detail_controls": slider_controls,
            "initial_scroll_span": initial_scroll_span,
            "scroll_check": scroll_info,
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
