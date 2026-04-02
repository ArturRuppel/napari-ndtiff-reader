from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from napari.qt.threading import thread_worker


# Preferred axis display order (channel is always handled separately)
_STACK_AXIS_ORDER = ["time", "position", "z"]

# Default colormaps cycled per channel
_COLORMAPS = ["green", "red", "cyan", "blue", "magenta", "yellow", "gray"]


class NDTiffLoaderWidget(QWidget):
    """Napari dock widget for exploring and loading NDTiff datasets."""

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.dataset = None
        self._summary = {}
        self._subset_controls: dict[str, QGroupBox] = {}

        self._build_ui()

    # ------------------------------------------------------------------ UI ---

    def _build_ui(self):
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        self.setLayout(outer)

        self._outer_scroll = QScrollArea()
        self._outer_scroll.setWidgetResizable(False)
        self._outer_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(self._outer_scroll)

        _root_container = QWidget()
        self._outer_scroll.setWidget(_root_container)

        root = QVBoxLayout()
        root.setSpacing(8)
        _root_container.setLayout(root)

        # --- folder picker ---
        folder_box = QGroupBox("Dataset folder")
        fl = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Select an NDTiff folder…")
        self._path_edit.setReadOnly(True)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse)
        fl.addWidget(self._path_edit)
        fl.addWidget(browse_btn)
        folder_box.setLayout(fl)
        root.addWidget(folder_box)

        # --- metadata panel ---
        info_box = QGroupBox("Dataset info")
        il = QVBoxLayout()
        self._info_text = QTextEdit()
        self._info_text.setReadOnly(True)
        self._info_text.setMinimumHeight(130)
        self._info_text.setMaximumHeight(200)
        self._info_text.setFontFamily("monospace")
        il.addWidget(self._info_text)
        info_box.setLayout(il)
        root.addWidget(info_box)

        # --- subset controls (hidden until a dataset is opened) ---
        self._subset_box = QGroupBox("Subset selection")
        self._subset_layout = QVBoxLayout()
        self._subset_box.setLayout(self._subset_layout)

        scroll = QScrollArea()
        scroll.setWidget(self._subset_box)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(320)
        scroll.setVisible(False)
        self._subset_scroll = scroll
        root.addWidget(scroll)

        # --- load button ---
        self._load_btn = QPushButton("Load into napari")
        self._load_btn.setEnabled(False)
        self._load_btn.clicked.connect(self._load)
        root.addWidget(self._load_btn)

        # --- export section (hidden until a dataset is opened) ---
        self._export_box = QGroupBox("Export")
        self._export_box.setVisible(False)
        export_layout = QVBoxLayout()

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Format:"))
        self._fmt_combo = QComboBox()
        self._fmt_combo.addItems(["OME-TIFF", "NDTiff"])
        self._fmt_combo.currentTextChanged.connect(self._on_format_changed)
        fmt_row.addWidget(self._fmt_combo)
        fmt_row.addStretch()
        export_layout.addLayout(fmt_row)

        out_row = QHBoxLayout()
        self._out_path = QLineEdit()
        self._out_path.setPlaceholderText("Output .ome.tiff file…")
        out_browse = QPushButton("Browse…")
        out_browse.clicked.connect(self._browse_output)
        out_row.addWidget(self._out_path)
        out_row.addWidget(out_browse)
        export_layout.addLayout(out_row)

        self._export_btn = QPushButton("Export selected subset")
        self._export_btn.clicked.connect(self._do_export)
        export_layout.addWidget(self._export_btn)

        self._export_box.setLayout(export_layout)
        root.addWidget(self._export_box)

        # --- status / progress ---
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._status = QLabel("")
        root.addWidget(self._progress)
        root.addWidget(self._status)

        root.addStretch()

        self._outer_scroll.widget().adjustSize()

    # --------------------------------------------------- folder / inspect ---

    def _browse(self):
        path = QFileDialog.getExistingDirectory(
            self, "Select NDTiff dataset folder", str(Path.home()),
            QFileDialog.Option.DontUseNativeDialog,
        )
        if path:
            self._inspect(path)

    def _inspect(self, path: str):
        from ndtiff import Dataset

        self._info_text.setText("Opening dataset…")
        self._load_btn.setEnabled(False)
        self._subset_scroll.setVisible(False)
        self._export_box.setVisible(False)
        self._status.setText("")

        try:
            self.dataset = Dataset(path)
        except Exception as exc:
            self._info_text.setText(f"Error opening dataset:\n{exc}")
            return

        self._path_edit.setText(path)
        self._summary = self.dataset.summary_metadata or {}
        self._update_info()
        self._rebuild_subset_controls()
        self._subset_scroll.setVisible(True)
        self._load_btn.setEnabled(True)
        self._export_box.setVisible(True)
        self._outer_scroll.widget().adjustSize()

    # -------------------------------------------------- metadata display ---

    def _update_info(self):
        d = self.dataset
        axes = d.axes
        summary = self._summary
        lines: list[str] = []

        # --- dimensions ---
        lines.append("Dimensions")
        ch_names = summary.get("ChNames", [])
        for ax in _STACK_AXIS_ORDER + ["channel"]:
            if ax not in axes:
                continue
            vals = sorted(axes[ax])
            if ax == "channel" and ch_names:
                names_str = ", ".join(str(ch_names[v]) if v < len(ch_names) else str(v) for v in vals)
                lines.append(f"  {'channel':<10}  {len(vals)}  [{names_str}]")
            else:
                lines.append(f"  {ax:<10}  {len(vals)}  [{vals[0]} … {vals[-1]}]")

        h = d.image_height
        w = d.image_width
        if h and w:
            lines.append(f"  {'image':<10}  {w} × {h} px  ({d.dtype.__name__})")

        # estimated full-dataset size
        if h and w and d.dtype:
            n_frames = 1
            for vals in axes.values():
                n_frames *= len(vals)
            total_bytes = n_frames * h * w * np.dtype(d.dtype).itemsize
            lines.append(f"  {'total size':<10}  {total_bytes / 1e9:.2f} GB")

        # --- physical metadata ---
        lines.append("")
        lines.append("Physical metadata")

        px = summary.get("PixelSizeUm")
        if px:
            lines.append(f"  Pixel size     {px} µm/px")
        else:
            # try from per-image metadata
            coords = d.get_image_coordinates_list()
            if coords:
                try:
                    meta = d.read_metadata(**coords[0])
                    px_img = meta.get("PixelSizeUm")
                    if px_img:
                        lines.append(f"  Pixel size     {px_img} µm/px  (from frame metadata)")
                        self._summary["_PixelSizeUm_fallback"] = px_img
                except Exception:
                    pass

        zstep = summary.get("z-step_um")
        if zstep and "z" in axes:
            lines.append(f"  Z-step         {zstep} µm")

        interval = summary.get("Interval_ms")
        if interval and "time" in axes:
            iv = float(interval)
            if iv > 0:
                lines.append(f"  Frame interval  {iv:.0f} ms  ({1000 / iv:.3f} fps)")

        custom = summary.get("CustomIntervals_ms")
        if custom and len(custom) > 1:
            lines.append("  (variable frame intervals detected)")

        self._info_text.setText("\n".join(lines))

    # ---------------------------------------------- subset control builder ---

    def _rebuild_subset_controls(self):
        # remove old widgets
        while self._subset_layout.count():
            item = self._subset_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._subset_controls.clear()

        axes = self.dataset.axes
        ch_names = self._summary.get("ChNames", [])

        for ax in _STACK_AXIS_ORDER:
            if ax not in axes:
                continue
            vals = sorted(axes[ax])
            w = self._make_range_widget(ax.capitalize(), vals)
            self._subset_layout.addWidget(w)
            self._subset_controls[ax] = w

        if "channel" in axes:
            vals = sorted(axes["channel"])
            labels = [
                ch_names[v] if v < len(ch_names) else str(v) for v in vals
            ]
            w = self._make_checklist("Channels", vals, labels)
            self._subset_layout.addWidget(w)
            self._subset_controls["channel"] = w

        h = self.dataset.image_height
        w_px = self.dataset.image_width
        if h and w_px:
            xy_w = self._make_xy_crop(h, w_px)
            self._subset_layout.addWidget(xy_w)
            self._subset_controls["_xy"] = xy_w

        ds_w = self._make_downscale_widget()
        self._subset_layout.addWidget(ds_w)
        self._subset_controls["_downscale"] = ds_w

    def _make_checklist(self, title: str, values: list, labels: list) -> QGroupBox:
        box = QGroupBox(title)
        layout = QVBoxLayout()
        checks: list[tuple] = []
        for val, label in zip(values, labels):
            cb = QCheckBox(str(label))
            cb.setChecked(True)
            layout.addWidget(cb)
            checks.append((val, cb))
        box.setLayout(layout)
        box._checks = checks
        box.get_selected = lambda: [v for v, cb in checks if cb.isChecked()]
        return box

    def _make_range_widget(self, title: str, values: list) -> QGroupBox:
        box = QGroupBox(title)
        layout = QHBoxLayout()
        mn, mx = int(min(values)), int(max(values))
        n = len(values)

        start = QSpinBox()
        start.setRange(mn, mx)
        start.setValue(mn)
        start.setMaximumWidth(48)

        stop = QSpinBox()
        stop.setRange(mn, mx)
        stop.setValue(mx)
        stop.setMaximumWidth(48)

        step = QSpinBox()
        step.setRange(1, max(1, n - 1))
        step.setValue(1)
        step.setMaximumWidth(48)

        layout.setSpacing(3)
        layout.addWidget(QLabel("Start:"))
        layout.addWidget(start)
        layout.addWidget(QLabel("Stop:"))
        layout.addWidget(stop)
        layout.addWidget(QLabel("Step:"))
        layout.addWidget(step)

        box.setLayout(layout)
        # expose as attribute references so the lambda captures correctly
        box._start = start
        box._stop = stop
        box._step = step
        box._values = values

        def get_selected():
            s = box._start.value()
            e = box._stop.value()
            k = box._step.value()
            return [v for v in box._values if s <= v <= e and (v - s) % k == 0]

        box.get_selected = get_selected
        return box

    def _make_xy_crop(self, height: int, width: int) -> QGroupBox:
        box = QGroupBox("XY crop (pixels)")
        layout = QHBoxLayout()

        x0 = QSpinBox(); x0.setRange(0, width - 1);  x0.setValue(0);      x0.setMaximumWidth(48)
        x1 = QSpinBox(); x1.setRange(1, width);       x1.setValue(width);  x1.setMaximumWidth(48)
        y0 = QSpinBox(); y0.setRange(0, height - 1);  y0.setValue(0);      y0.setMaximumWidth(48)
        y1 = QSpinBox(); y1.setRange(1, height);       y1.setValue(height); y1.setMaximumWidth(48)

        layout.setSpacing(3)
        layout.addWidget(QLabel("X:"))
        layout.addWidget(x0)
        layout.addWidget(QLabel("–"))
        layout.addWidget(x1)
        layout.addWidget(QLabel("Y:"))
        layout.addWidget(y0)
        layout.addWidget(QLabel("–"))
        layout.addWidget(y1)

        box.setLayout(layout)
        box._x0 = x0; box._x1 = x1
        box._y0 = y0; box._y1 = y1
        box.get_crop = lambda: (box._y0.value(), box._y1.value(),
                                box._x0.value(), box._x1.value())
        return box

    def _make_downscale_widget(self) -> QGroupBox:
        box = QGroupBox("Downscale (factor)")
        layout = QHBoxLayout()
        layout.setSpacing(3)

        x_sp = QSpinBox(); x_sp.setRange(1, 64); x_sp.setValue(1); x_sp.setMaximumWidth(48)
        y_sp = QSpinBox(); y_sp.setRange(1, 64); y_sp.setValue(1); y_sp.setMaximumWidth(48)

        layout.addWidget(QLabel("X:"))
        layout.addWidget(x_sp)
        layout.addWidget(QLabel("Y:"))
        layout.addWidget(y_sp)

        z_sp = None
        if self.dataset is not None and "z" in self.dataset.axes:
            z_sp = QSpinBox(); z_sp.setRange(1, 64); z_sp.setValue(1); z_sp.setMaximumWidth(48)
            layout.addWidget(QLabel("Z:"))
            layout.addWidget(z_sp)

        layout.addStretch()
        box.setLayout(layout)
        box._x_sp = x_sp
        box._y_sp = y_sp
        box._z_sp = z_sp
        box.get_factors = lambda: (
            z_sp.value() if z_sp is not None else 1,
            y_sp.value(),
            x_sp.value(),
        )
        return box

    # ------------------------------------------------------ collect selection ---

    def _collect_selection(self) -> tuple[dict, Optional[tuple]]:
        sel: dict[str, list] = {}
        for ax, ctrl in self._subset_controls.items():
            if ax.startswith("_"):
                continue
            sel[ax] = ctrl.get_selected()

        xy = None
        if "_xy" in self._subset_controls:
            xy = self._subset_controls["_xy"].get_crop()
            h = self.dataset.image_height
            w = self.dataset.image_width
            # treat full-frame as no crop (faster)
            if xy == (0, h, 0, w):
                xy = None

        return sel, xy

    def _collect_downscale(self) -> tuple[int, int, int]:
        """Return (z_factor, y_factor, x_factor); all 1 if widget absent."""
        if "_downscale" in self._subset_controls:
            return self._subset_controls["_downscale"].get_factors()
        return (1, 1, 1)

    # ------------------------------------------------------ load into napari ---

    def _load(self):
        sel, xy_crop = self._collect_selection()
        z_ds, y_ds, x_ds = self._collect_downscale()

        for ax, chosen in sel.items():
            if not chosen:
                self._status.setText(f"Nothing selected for axis '{ax}'.")
                return

        d = self.dataset
        summary = self._summary
        all_vals = {ax: sorted(d.axes[ax]) for ax in d.axes}

        # physical scale (prefer per-frame fallback for pixel size)
        px = float(
            summary.get("PixelSizeUm")
            or summary.get("_PixelSizeUm_fallback")
            or 1.0
        )
        zstep = float(summary.get("z-step_um") or 1.0)
        interval_ms = float(summary.get("Interval_ms") or 1.0)
        # adjust physical scale for downsampling
        scale_per_axis = {"time": interval_ms, "z": zstep * z_ds, "position": 1.0}

        stack_axes = [ax for ax in _STACK_AXIS_ORDER if ax in d.axes]
        channels = sel.get("channel", [None] if "channel" not in d.axes else [])
        ch_names = summary.get("ChNames", [])

        # pre-build coordinate list once — used to filter empty frames per channel
        all_coords = d.get_image_coordinates_list()

        # Axes to stack are determined once by the user's selection, not per-channel.
        # This ensures all channels produce arrays with the same set of dimensions,
        # preventing napari from misaligning axes when channels differ in coverage
        # (e.g. a bright-field channel with only 1 z-slice vs. fluorescence with many).
        global_axes_to_stack = [
            ax for ax in stack_axes
            if len(sel.get(ax, all_vals[ax])) > 1
        ]

        n_layers = len(channels) if channels else 1
        self._progress.setMaximum(n_layers)
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._status.setText("Building layers…")

        for layer_idx, ch in enumerate(channels or [None]):
            try:
                # restrict each axis to values that have real data for this channel
                ch_coords = [
                    c for c in all_coords
                    if ch is None or c.get("channel") == ch
                ]
                valid_for_ax = {
                    ax: set(c[ax] for c in ch_coords if ax in c)
                    for ax in stack_axes
                }

                # Fix channel and any axes the user selected only 1 value for.
                # Axes in global_axes_to_stack are always stacked (never fixed),
                # even if this channel only has 1 valid value for that axis.
                fixed = {}
                if ch is not None:
                    fixed["channel"] = ch
                for ax in stack_axes:
                    if ax not in global_axes_to_stack:
                        user_sel = sel.get(ax, all_vals[ax])
                        eff_fixed = [v for v in user_sel if v in valid_for_ax.get(ax, set())]
                        fixed[ax] = eff_fixed[0] if eff_fixed else (user_sel[0] if user_sel else 0)

                arr = d.as_array(axes=global_axes_to_stack, **fixed)
                # arr shape: (*[len(all_vals[ax]) for ax in global_axes_to_stack], H, W)

                # build index tuple — slice to the per-channel effective values only
                index: list = []
                remaining_axes: list[str] = []
                for ax in global_axes_to_stack:
                    user_sel = sel.get(ax, all_vals[ax])
                    eff = [v for v in user_sel if v in valid_for_ax.get(ax, set())]
                    if not eff:
                        # channel has no data here; keep first user value (ndtiff fills zeros)
                        eff = user_sel[:1] or all_vals[ax][:1]
                    av = all_vals[ax]
                    idxs = [av.index(v) for v in eff]
                    # prefer slice if values are uniformly spaced in the original axis
                    diffs = [idxs[i + 1] - idxs[i] for i in range(len(idxs) - 1)]
                    if not diffs or len(set(diffs)) == 1:
                        step = diffs[0] if diffs else 1
                        s = slice(idxs[0], idxs[-1] + 1, step)
                        index.append(s)
                    else:
                        index.append(idxs)
                    remaining_axes.append(ax)

                # apply spatial axes (always full then crop)
                index.append(slice(None))  # Y
                index.append(slice(None))  # X
                arr = arr[tuple(index)]

                # XY crop
                if xy_crop:
                    y0, y1, x0, x1 = xy_crop
                    arr = arr[..., y0:y1, x0:x1]

                # downscale
                if z_ds > 1 or y_ds > 1 or x_ds > 1:
                    ds_idx = [
                        slice(None, None, z_ds) if ax == "z" else slice(None)
                        for ax in remaining_axes
                    ]
                    ds_idx += [slice(None, None, y_ds), slice(None, None, x_ds)]
                    arr = arr[tuple(ds_idx)]

                # Do not squeeze singleton stack dims — channels may legitimately have
                # fewer slices on an axis (e.g. 1 z-slice), and squeezing would make
                # their arrays lower-dimensional than other channels, causing napari to
                # misalign axes via left-padding.
                final_axes = list(remaining_axes)

                scale = tuple(scale_per_axis.get(ax, 1.0) for ax in final_axes) + (px * y_ds, px * x_ds)

                # layer name
                if ch is not None:
                    if ch_names and int(ch) < len(ch_names):
                        name = str(ch_names[int(ch)])
                    else:
                        name = f"Channel {ch}"
                else:
                    name = "Image"

                cmap = _COLORMAPS[layer_idx % len(_COLORMAPS)]

                self.viewer.add_image(
                    arr,
                    name=name,
                    colormap=cmap,
                    blending="additive",
                    scale=scale,
                )

                # set axis labels on the viewer dims
                try:
                    n_dims = arr.ndim
                    spatial_labels = ["y", "x"]
                    all_labels = final_axes + spatial_labels
                    # pad if viewer has more dims
                    current = list(self.viewer.dims.axis_labels)
                    for i, label in enumerate(reversed(all_labels)):
                        dim_idx = len(current) - 1 - i
                        if dim_idx >= 0:
                            current[dim_idx] = label
                    self.viewer.dims.axis_labels = current
                except Exception:
                    pass

            except Exception as exc:
                self._status.setText(f"Error loading channel {ch}: {exc}")
                import traceback; traceback.print_exc()

            self._progress.setValue(layer_idx + 1)

        self._status.setText(f"Loaded {n_layers} layer(s).")
        self._progress.setVisible(False)

    # ----------------------------------------------------------------- export ---

    def _on_format_changed(self, fmt: str):
        if fmt == "OME-TIFF":
            self._out_path.setPlaceholderText("Output .ome.tiff file…")
        else:
            self._out_path.setPlaceholderText("Output NDTiff folder…")
        self._out_path.clear()

    def _browse_output(self):
        fmt = self._fmt_combo.currentText()
        if fmt == "OME-TIFF":
            path, _ = QFileDialog.getSaveFileName(
                self, "Save OME-TIFF", str(Path.home()),
                "OME-TIFF (*.ome.tiff *.tiff *.tif)",
                options=QFileDialog.Option.DontUseNativeDialog,
            )
            if path and not path.endswith((".ome.tiff", ".tiff", ".tif")):
                path += ".ome.tiff"
        else:
            path = QFileDialog.getExistingDirectory(
                self, "Select output NDTiff folder", str(Path.home()),
                QFileDialog.Option.DontUseNativeDialog,
            )
        if path:
            self._out_path.setText(path)

    def _do_export(self):
        output_path = self._out_path.text().strip()
        if not output_path:
            self._status.setText("Select an output path first.")
            return

        sel, xy_crop = self._collect_selection()
        for ax, chosen in sel.items():
            if not chosen:
                self._status.setText(f"Nothing selected for axis '{ax}'.")
                return
        downscale = self._collect_downscale()

        d = self.dataset
        summary = dict(self._summary)
        all_vals = {ax: sorted(d.axes[ax]) for ax in d.axes}

        # pre-compute total for progress bar
        z_ds = downscale[0]
        n_pos = len(sel.get("position", all_vals.get("position", [None])))
        n_ch  = len(sel.get("channel",  all_vals.get("channel",  [None])))
        n_t   = len(sel.get("time", all_vals["time"])) if "time" in d.axes else 1
        n_z   = len(sel.get("z",    all_vals["z"]))    if "z"    in d.axes else 1
        # adjust z count for downscale (frames that will actually be written)
        n_z   = max(1, (n_z + z_ds - 1) // z_ds)
        total = n_pos * n_ch * n_t * n_z

        self._export_btn.setEnabled(False)
        self._load_btn.setEnabled(False)
        self._progress.setMaximum(total)
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._status.setText("Exporting…")

        fmt = self._fmt_combo.currentText()
        if fmt == "OME-TIFF":
            worker = _make_ome_tiff_worker(d, sel, xy_crop, downscale, summary, output_path)
        else:
            worker = _make_ndtiff_worker(d, sel, xy_crop, downscale, summary, output_path)

        worker.yielded.connect(self._progress.setValue)
        worker.returned.connect(self._on_export_done)
        worker.errored.connect(self._on_export_error)
        worker.start()
        self._export_worker = worker  # keep reference

    def _on_export_done(self, output_path: str):
        self._status.setText(f"Saved: {Path(output_path).name}")
        self._progress.setVisible(False)
        self._export_btn.setEnabled(True)
        self._load_btn.setEnabled(True)

    def _on_export_error(self, exc: Exception):
        self._status.setText(f"Export failed: {exc}")
        self._progress.setVisible(False)
        self._export_btn.setEnabled(True)
        self._load_btn.setEnabled(True)
        import traceback; traceback.print_exc()


# ────────────────────────────── module-level helpers ─────────────────────────

def _axis_slices(stack_axes: list, sel: dict, all_vals: dict) -> list:
    """Return a slice/index list for each axis in stack_axes."""
    slices = []
    for ax in stack_axes:
        if ax not in sel:
            slices.append(slice(None))
            continue
        chosen = sel[ax]
        av = all_vals[ax]
        idxs = [av.index(v) for v in chosen]
        if not idxs:
            slices.append(slice(0, 0))
        elif len(idxs) == 1:
            slices.append(slice(idxs[0], idxs[0] + 1))
        else:
            diffs = [idxs[i + 1] - idxs[i] for i in range(len(idxs) - 1)]
            if len(set(diffs)) == 1:
                slices.append(slice(idxs[0], idxs[-1] + 1, diffs[0]))
            else:
                slices.append(idxs)
    return slices


def _reorder_to_ome(data: np.ndarray, stack_axes: list) -> tuple:
    """
    Input:  (C, *stack_axes_dims, H, W)  where stack_axes is a subset of ['time','z'].
    Output: (data_reordered, ome_axes_string) in standard OME order (T,C,Z,Y,X).
    """
    has_t = "time" in stack_axes
    has_z = "z"    in stack_axes
    if has_t and has_z:
        return np.moveaxis(data, 0, 1), "TCZYX"   # (C,T,Z,H,W) → (T,C,Z,H,W)
    elif has_t:
        return np.moveaxis(data, 0, 1), "TCYX"    # (C,T,H,W)   → (T,C,H,W)
    elif has_z:
        return data, "CZYX"                        # (C,Z,H,W)   — already good
    else:
        return data, "CYX"                         # (C,H,W)     — already good


def _make_ome_tiff_worker(d, sel, xy_crop, downscale, summary, output_path):
    @thread_worker
    def _run():
        import tifffile

        z_ds, y_ds, x_ds = downscale

        all_vals  = {ax: sorted(d.axes[ax]) for ax in d.axes}
        channels  = sel.get("channel",  sorted(d.axes["channel"])  if "channel"  in d.axes else [None])
        positions = sel.get("position", sorted(d.axes["position"]) if "position" in d.axes else [None])
        # stack axes: time and z only (position/channel handled via fixed kwargs)
        stack_axes = [ax for ax in ("time", "z") if ax in d.axes]

        px          = float(summary.get("PixelSizeUm") or summary.get("_PixelSizeUm_fallback") or 1.0)
        zstep       = float(summary.get("z-step_um")   or 1.0)
        interval_ms = float(summary.get("Interval_ms") or 0.0)
        ch_names    = summary.get("ChNames", [])

        output = Path(output_path)
        count  = 0
        n_z_sel = len(sel.get("z", all_vals.get("z", [0])))
        frames_per_ch = (
            len(sel.get("time", all_vals.get("time", [0]))) *
            max(1, (n_z_sel + z_ds - 1) // z_ds)
        )

        for pos in positions:
            # one file per position when multiple are selected
            if len(positions) > 1 and pos is not None:
                stem = output.name
                for ext in (".ome.tiff", ".ome.tif", ".tiff", ".tif"):
                    stem = stem.replace(ext, "")
                pos_path = output.parent / f"{stem}_pos{pos}.ome.tiff"
            else:
                pos_path = output

            # compute each channel array
            ch_arrays = []
            for ch in channels:
                fixed = {}
                if pos is not None: fixed["position"] = pos
                if ch  is not None: fixed["channel"]  = ch

                arr = d.as_array(axes=stack_axes, **fixed)
                slices = _axis_slices(stack_axes, sel, all_vals)
                # bake z downscale into the z slice
                if z_ds > 1 and "z" in stack_axes:
                    zi = stack_axes.index("z")
                    s = slices[zi]
                    if isinstance(s, slice):
                        slices[zi] = slice(s.start, s.stop,
                                           (s.step or 1) * z_ds)
                    else:  # list of indices
                        slices[zi] = s[::z_ds]
                arr = arr[tuple(slices + [slice(None), slice(None)])]
                if xy_crop:
                    y0, y1, x0, x1 = xy_crop
                    arr = arr[..., y0:y1, x0:x1]
                if y_ds > 1 or x_ds > 1:
                    arr = arr[..., ::y_ds, ::x_ds]

                ch_arrays.append(np.asarray(arr))
                count += frames_per_ch
                yield count

            # stack channels → (C, *stack_dims, H, W), then reorder to OME
            data = np.stack(ch_arrays, axis=0)
            data, axes_str = _reorder_to_ome(data, stack_axes)

            # OME channel metadata
            ch_meta_names = []
            for ch in channels:
                if ch is not None and ch_names and int(ch) < len(ch_names):
                    ch_meta_names.append(str(ch_names[int(ch)]))
                else:
                    ch_meta_names.append(f"Channel {ch}" if ch is not None else "Image")

            meta = {
                "axes": axes_str,
                "Channel": {"Name": ch_meta_names},
                "PhysicalSizeX": px * x_ds, "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": px * y_ds, "PhysicalSizeYUnit": "µm",
            }
            if "z" in stack_axes:
                meta.update({"PhysicalSizeZ": zstep * z_ds, "PhysicalSizeZUnit": "µm"})
            if "time" in stack_axes and interval_ms > 0:
                meta.update({"TimeIncrement": interval_ms / 1000, "TimeIncrementUnit": "s"})

            tifffile.imwrite(
                str(pos_path),
                data,
                photometric="minisblack",
                metadata=meta,
            )

        return str(pos_path if len(positions) == 1 else output)

    return _run()


def _make_ndtiff_worker(d, sel, xy_crop, downscale, summary, output_path):
    @thread_worker
    def _run():
        from ndtiff.ndtiff_dataset import NDTiffDataset

        z_ds, y_ds, x_ds = downscale
        xy_scale = max(y_ds, x_ds)  # assume square pixels; scale by the larger factor

        all_coords = d.get_image_coordinates_list()

        def matches(coord):
            for ax, chosen in sel.items():
                if ax in coord and coord[ax] not in chosen:
                    return False
            return True

        selected_coords = [c for c in all_coords if matches(c)]

        # strip internal keys and adjust pixel size in summary metadata
        out_summary = {k: v for k, v in summary.items() if not k.startswith("_")}
        if xy_scale > 1 and "PixelSizeUm" in out_summary and out_summary["PixelSizeUm"]:
            out_summary["PixelSizeUm"] = float(out_summary["PixelSizeUm"]) * xy_scale
        out_ds = NDTiffDataset(output_path, summary_metadata=out_summary, writable=True)

        written = 0
        for i, coord in enumerate(selected_coords):
            # z downscale: skip frames whose z index is not on the stride
            if z_ds > 1 and "z" in coord and coord["z"] % z_ds != 0:
                continue

            img = d.read_image(**coord)
            if img is None:
                continue

            if xy_crop:
                y0, y1, x0, x1 = xy_crop
                img = img[y0:y1, x0:x1]
            if y_ds > 1 or x_ds > 1:
                img = img[::y_ds, ::x_ds]
            img = np.ascontiguousarray(img)

            try:
                frame_meta = d.read_metadata(**coord) or {}
            except Exception:
                frame_meta = {}

            # adjust pixel size in per-frame metadata
            if xy_scale > 1 and "PixelSizeUm" in frame_meta and frame_meta["PixelSizeUm"]:
                frame_meta = dict(frame_meta)
                frame_meta["PixelSizeUm"] = float(frame_meta["PixelSizeUm"]) * xy_scale

            # remap z coordinate so output indices are contiguous
            out_coord = dict(coord)
            if z_ds > 1 and "z" in out_coord:
                out_coord["z"] = out_coord["z"] // z_ds

            out_ds.put_image(out_coord, img, frame_meta)
            written += 1
            yield written

        out_ds.finish()
        return output_path

    return _run()
