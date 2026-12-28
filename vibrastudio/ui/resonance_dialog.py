"""Resonance test on the shaker: modes from the impact test -> sine dwells run by ECON VCS."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from ..applog import log as applog
from ..shaker import ucn
from ..shaker.resonance import Plan, ResonanceRun, Step
from ..shaker.vcs import Vcs, VcsError, vcs_process_running

DEFAULT_TEMPLATE = Path("outputs") / "vcs" / "dwell_template.ucn"
COLS = ["Run", "Mode", "Frequency (Hz)", "Damping (%)", "Half-power band (Hz)", "Base level (g peak)"]


class ResonanceDialog(QDialog):
    _log_line = Signal(str)
    _finished = Signal(bool)

    def __init__(self, parent, get_engine, channels, modes: list[dict], heights: dict[str, float] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Resonance test on the shaker (ECON VCS)")
        self.resize(900, 680)
        self.setWindowFlag(Qt.WindowMinMaxButtonsHint, True)
        self.get_engine = get_engine
        self.channels = list(channels)
        self.heights = heights or {}
        self.vcs = Vcs()
        self.run: ResonanceRun | None = None
        self._current = ""
        self.settings = QSettings("VibraStudio", "VibraStudio")

        lay = QVBoxLayout(self)
        self.vcs_label = QLabel("VCS: …")
        self.vcs_label.setWordWrap(True)
        lay.addWidget(self.vcs_label)
        self.banner = QLabel("")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setMinimumHeight(64)
        lay.addWidget(self.banner)
        self._banner("idle")

        row = QHBoxLayout()
        row.addWidget(QLabel("Template project"))
        self.tpl_edit = QLineEdit(str(self.settings.value("vcs_template", "") or DEFAULT_TEMPLATE))
        row.addWidget(self.tpl_edit, stretch=1)
        b = QPushButton("Browse…"); b.clicked.connect(self._browse); row.addWidget(b)
        lay.addLayout(row)
        self.tpl_label = QLabel("")
        self.tpl_label.setWordWrap(True)
        lay.addWidget(self.tpl_label)
        self.tpl_edit.editingFinished.connect(self._show_template)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.table, stretch=2)
        row = QHBoxLayout()
        b = QPushButton("Add row"); b.clicked.connect(lambda: self._add_row(None)); row.addWidget(b)
        b = QPushButton("Load modes.csv…"); b.clicked.connect(self._load_csv); row.addWidget(b)
        row.addWidget(QLabel("Level for all"))
        self.level_all = QDoubleSpinBox(); self.level_all.setRange(0.001, ucn.MAX_LEVEL_G); self.level_all.setDecimals(3)
        self.level_all.setSingleStep(0.01); self.level_all.setValue(float(self.settings.value("vcs_level", 0.03)))
        row.addWidget(self.level_all)
        b = QPushButton("Apply"); b.clicked.connect(self._apply_level); row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        g = QGridLayout()
        self.settle = QDoubleSpinBox(); self.settle.setRange(2, 300); self.settle.setValue(10); self.settle.setSuffix(" s")
        self.record = QDoubleSpinBox(); self.record.setRange(2, 120); self.record.setValue(20); self.record.setSuffix(" s")
        self.limit = QDoubleSpinBox(); self.limit.setRange(0.5, 500); self.limit.setValue(30); self.limit.setSuffix(" g")
        self.tune = QCheckBox("Find the resonance first (narrow sweep, +/-3 %), then dwell there"); self.tune.setChecked(True)
        self.disp = QComboBox()
        for text, key in (("Auto: record it when it is connected", "auto"), ("On: required, do not start without it", "on"), ("Off", "off")):
            self.disp.addItem(text, key)
        self.disp.setCurrentIndex(max(0, self.disp.findData(str(self.settings.value("vcs_cl3000_mode", "auto")))))
        self.disp.setToolTip("KEYENCE CL-3000 on USB. CL-NavigatorN must be closed while a run records it.")
        self.base_box = QComboBox()
        for c in self.channels:
            self.base_box.addItem(c.label)
        self.base_box.addItem("(none: do not check)")
        self._pick_base()
        g.addWidget(QLabel("Wait at level"), 0, 0); g.addWidget(self.settle, 0, 1)
        g.addWidget(QLabel("Record"), 0, 2); g.addWidget(self.record, 0, 3)
        g.addWidget(QLabel("Stop if any sensor exceeds"), 0, 4); g.addWidget(self.limit, 0, 5)
        g.addWidget(QLabel("Table (base) sensor"), 1, 0); g.addWidget(self.base_box, 1, 1)
        g.addWidget(self.tune, 1, 2, 1, 4)
        g.addWidget(QLabel("CL-3000 displacement sensor"), 2, 0); g.addWidget(self.disp, 2, 1, 1, 3)
        lay.addLayout(g)

        row = QHBoxLayout()
        self.make_btn = QPushButton("Create projects only"); self.make_btn.clicked.connect(self._make_only)
        self.run_btn = QPushButton("Run on the shaker"); self.run_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton("Stop"); self.stop_btn.clicked.connect(self._stop); self.stop_btn.setEnabled(False)
        for b in (self.make_btn, self.run_btn, self.stop_btn):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.log_box = QPlainTextEdit(); self.log_box.setReadOnly(True)
        lay.addWidget(self.log_box, stretch=3)

        self._log_line.connect(self._append)
        self._finished.connect(self._on_finished)
        for m in modes:
            self._add_row(m)
        self._show_template()
        self.timer = QTimer(self); self.timer.setInterval(1000); self.timer.timeout.connect(self._poll); self.timer.start()
        self._poll()

    def _banner(self, state: str, text: str = "") -> None:
        """Large sign readable from across the room: when to press record on the camera."""
        look = {"idle": ("#3a3f4b", "#9aa0aa", "not running"),
                "wait": ("#3a3f4b", "#e5c07b", text or "WAIT"),
                "record": ("#c0392b", "#ffffff", text or "RECORD NOW"),
                "done": ("#2e7d32", "#ffffff", text or "DONE")}[state]
        self.banner.setText(look[2])
        self.banner.setStyleSheet(f"background: {look[0]}; color: {look[1]}; font-size: 30px; font-weight: bold; border-radius: 6px;")

    @staticmethod
    def _beep(pattern: tuple) -> None:
        def run() -> None:
            try:
                import winsound
                for f, ms in pattern:
                    winsound.Beep(f, ms)
            except Exception:  # noqa: BLE001 - no sound device is not a reason to stop
                pass
        import threading
        threading.Thread(target=run, daemon=True).start()

    # -- table ---------------------------------------------------------------
    def _add_row(self, m: dict | None, level: float | None = None) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        chk = QTableWidgetItem(); chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
        fn = float(m["fn"]) if m else 0.0
        zeta = float(m.get("zeta", 0.0)) if m else 0.0
        chk.setCheckState(Qt.Checked if (m is None or 5.0 <= fn <= 400.0) else Qt.Unchecked)
        self.table.setItem(r, 0, chk)
        vals = [f"{r + 1}", f"{fn:.2f}", f"{100 * zeta:.2f}", f"{2 * zeta * fn:.2f}", f"{(self.level_all.value() if level is None else level):.3f}"]
        for c, v in enumerate(vals, start=1):
            it = QTableWidgetItem(v)
            if c == 4:
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(r, c, it)

    def load_plan(self, plan: dict) -> None:
        """Fill the dialog from a plan: {template, steps: [{freq, level_g, zeta}], settle_s, record_s, search, limit_g}."""
        if plan.get("template"):
            self.tpl_edit.setText(str(plan["template"]))
        self.table.setRowCount(0)
        for st in plan.get("steps", []):
            self._add_row({"fn": float(st["freq"]), "zeta": float(st.get("zeta", 0.0))}, float(st.get("level_g", self.level_all.value())))
            if st.get("label"):
                self.table.item(self.table.rowCount() - 1, 1).setText(str(st["label"]))
            self.table.item(self.table.rowCount() - 1, 0).setCheckState(Qt.Checked)
        if "settle_s" in plan:
            self.settle.setValue(float(plan["settle_s"]))
        if "record_s" in plan:
            self.record.setValue(float(plan["record_s"]))
        if "limit_g" in plan:
            self.limit.setValue(float(plan["limit_g"]))
        if "search" in plan:
            self.tune.setChecked(bool(plan["search"]))
        if "cl3000" in plan:
            mode = {True: "on", False: "off"}.get(plan["cl3000"], str(plan["cl3000"]).lower())
            self.disp.setCurrentIndex(max(0, self.disp.findData(mode)))
        self._show_template()

    def _load_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "modes.csv of a saved impact test", "outputs", "modes.csv (*.csv)")
        if not path:
            return
        try:
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.table.setRowCount(0)
            for r in rows:
                self._add_row({"fn": float(r["fn_hz"]), "zeta": float(r["zeta_pct"]) / 100.0})
            self._append(f"loaded {len(rows)} modes from {path}")
        except (OSError, KeyError, ValueError) as exc:
            self._append(f"could not read {path}: {exc}")

    def _apply_level(self) -> None:
        for r in range(self.table.rowCount()):
            self.table.item(r, 5).setText(f"{self.level_all.value():.3f}")

    def _steps(self) -> list[Step]:
        steps = []
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() != Qt.Checked:
                continue
            try:
                f = float(self.table.item(r, 2).text()); z = float(self.table.item(r, 3).text()) / 100.0
                a = float(self.table.item(r, 5).text())
            except ValueError:
                raise ucn.UcnError(f"row {r + 1}: not a number") from None
            if not ucn.F_MIN <= f <= ucn.F_MAX or not 0 < a <= ucn.MAX_LEVEL_G:
                raise ucn.UcnError(f"row {r + 1}: frequency or level out of range")
            name = self.table.item(r, 1).text().strip() or str(r + 1)
            steps.append(Step(f"mode{name}" if name.isdigit() else name.replace(" ", "_"), f, a, max(z, 0.0)))
        if not steps:
            raise ucn.UcnError("no mode is ticked")
        return steps

    # -- template --------------------------------------------------------------
    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "VCS sine project with one dwell entry", str(Path(self.tpl_edit.text()).parent),
                                              "VCS project (*.ucn)")
        if path:
            self.tpl_edit.setText(path)
            self._show_template()

    def _show_template(self) -> bool:
        path = self.tpl_edit.text().strip()
        try:
            if Path(path).suffix.lower() != ".ucn":
                raise ucn.UcnError("not a project saved by VCS (*.ucn)")
            p = ucn.read(path)
            self.tpl_label.setText(f"Template: {p.describe()}. Channels, limits and control settings are taken from it.")
            self.tpl_label.setStyleSheet("")
            self.settings.setValue("vcs_template", path)
            return True
        except (OSError, ucn.UcnError) as exc:
            self.tpl_label.setText(f"Template not usable: {exc}. Choose a Sine project saved by VCS (*.ucn) with a flat two-point "
                                   "profile and one entry (sweep or dwell) in the schedule.")
            self.tpl_label.setStyleSheet("color: #e06c75;")
            return False

    def _pick_base(self) -> None:
        cand = [(self.heights.get(c.label.split("_")[0], 1e9), i) for i, c in enumerate(self.channels)
                if c.direction == "Y" and c.label.split("_")[0] in self.heights]
        self.base_box.setCurrentIndex(min(cand)[1] if cand else self.base_box.count() - 1)

    # -- actions ----------------------------------------------------------------
    def _plan(self) -> Plan:
        if not self._show_template():
            raise ucn.UcnError("no usable template")
        base = self.base_box.currentIndex()
        if base >= len(self.channels):
            base = -1
        resp = []
        if base >= 0:
            d = self.channels[base].direction
            resp = [i for i, c in enumerate(self.channels) if i != base and c.direction == d and not c.label.upper().startswith("HAMMER")]
        out = Path("outputs") / f"resonance_{datetime.now():%Y%m%d_%H%M%S}"
        self.settings.setValue("vcs_level", self.level_all.value())
        self.settings.setValue("vcs_cl3000_mode", str(self.disp.currentData()))
        return Plan(self.tpl_edit.text().strip(), str(out), self._steps(), settle_s=self.settle.value(),
                    record_s=self.record.value(), search=self.tune.isChecked(), limit_g=self.limit.value(),
                    base=base, responses=resp, cl3000=str(self.disp.currentData()))

    def _make_only(self) -> None:
        try:
            plan = self._plan()
            out = Path(plan.out_dir); out.mkdir(parents=True, exist_ok=True)
            for n, s in enumerate(plan.steps, start=1):
                p = out / f"{n:02d}_{s.label}_{s.freq:.1f}Hz_{s.level_g:g}g.ucn"
                made = ucn.make_dwell(plan.template, p, s.freq, s.level_g, int(plan.settle_s + plan.record_s + 30))
                self._append(f"{p}: {made.describe()}")
        except (ucn.UcnError, OSError) as exc:
            self._append(f"not created: {exc}")

    def _start(self) -> None:
        if self.run is not None and self.run.is_alive():
            return
        try:
            plan = self._plan()
            if not self.vcs.status().connected and not vcs_process_running():
                raise VcsError("VCS is not running. Start Vibration Control and open the Sine test.")
        except (ucn.UcnError, VcsError, OSError) as exc:
            self._append(f"not started: {exc}")
            return
        if self.get_engine() is None:
            self._append("VibraStudio is not streaming: the shaker will run, but nothing is checked or recorded.")
        labels = [c.label for c in self.channels]
        self.run = ResonanceRun(self.vcs, plan, self.get_engine, labels, self._log_line.emit,
                                lambda ok, res: self._finished.emit(ok))
        self.run_btn.setEnabled(False); self.make_btn.setEnabled(False); self.stop_btn.setEnabled(True)
        self._append(f"output folder: {plan.out_dir}")
        self.run.start()

    def _stop(self) -> None:
        if self.run is not None:
            self.run.request_stop()
            self._append("stop requested")

    def _on_finished(self, ok: bool) -> None:
        self.run_btn.setEnabled(True); self.make_btn.setEnabled(True); self.stop_btn.setEnabled(False)

    def _append(self, text: str) -> None:
        self.log_box.appendPlainText(text)
        applog(f"resonance: {text}")
        if "start the camera now" in text:
            self._banner("record", "RECORD NOW  (" + (self._current or "") + ")")
            self._beep(((1200, 250), (1200, 250), (1200, 250)))
        elif "   saved " in text or "nothing is recorded" in text:
            self._banner("wait", "recorded - next test is being prepared")
            self._beep(((700, 500),))
        elif ": search sweep" in text or ": dwell project" in text:
            self._current = text.split("  ", 1)[-1].split(":", 1)[0].strip()
            self._banner("wait", f"{self._current}: preparing (do not record yet)")
        elif "all modes done" in text:
            self._banner("done", "ALL DONE")
        elif "STOPPED" in text:
            self._banner("done", "STOPPED - see the log")

    def _poll(self) -> None:
        try:
            s = self.vcs.status()
            self.vcs_label.setText("VCS: " + s.line())
        except VcsError as exc:
            self.vcs_label.setText(f"VCS: {exc}")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.run is not None and self.run.is_alive():
            self.run.request_stop()
            self.run.join(timeout=70)
        self.timer.stop()
        self.vcs.close()
        super().closeEvent(event)
