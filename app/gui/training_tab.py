"""Training tab: prepare the dataset for the active project and show its report.

Model training itself arrives in Phase 4; the Train button stays disabled
until then and says so in the UI.
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.dataset.project import build_project_dataset
from app.dataset.torch_data import build_key_vocab
from app.control.live import LiveController
from app.control.sender import InputSender
from app.safety.hotkeys import HotkeyController
from app.training.trainer import TrainConfig, train
from datetime import datetime


class TrainWorker(QThread):
    """Runs training in a background thread so the window stays responsive."""

    progress = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, samples_train, samples_val, vocab, out_dir: Path, cfg: TrainConfig) -> None:
        """Hold the data and settings for one run."""
        super().__init__()
        self._train = samples_train
        self._val = samples_val
        self._vocab = vocab
        self._out_dir = out_dir
        self._cfg = cfg

    def run(self) -> None:
        """Train and report each epoch through the progress signal."""
        try:
            res = train(self._train, self._val, self._vocab, self._out_dir, self._cfg)
            for h in res.history:
                line = f"эпоха {h['epoch']}: train {h['train_loss']:.4f}"
                if "val_loss" in h:
                    line += f", val {h['val_loss']:.4f}, точность {h['val_binary_accuracy']:.3f}"
                self.progress.emit(line)
            self.finished_ok.emit(str(res.best_checkpoint))
        except Exception as exc:  # reported in the UI, not swallowed
            self.failed.emit(f"{type(exc).__name__}: {exc}")
from datetime import datetime


class TrainingTab(QWidget):
    """Prepare the dataset, train the policy, and show progress for the active project."""

    _stopped_signal = Signal()

    def __init__(self, data_dir: Path, validation_split: float, test_split: float, seed: int) -> None:
        """Create the tab. Split parameters come from the config."""
        super().__init__()
        self._data_dir = Path(data_dir)
        self._validation_split = validation_split
        self._test_split = test_split
        self._seed = seed
        self._project_id: str | None = None
        self._project_name = ""
        self._dataset = None
        self._worker: TrainWorker | None = None
        self._best_checkpoint: Path | None = None

        self._title = QLabel("Выберите проект на вкладке «Проекты».")
        self._report = QPlainTextEdit()
        self._report.setReadOnly(True)
        self._btn_prepare = QPushButton("1. Подготовить датасет")
        self._btn_train = QPushButton("2. Обучить")
        self._btn_train.setEnabled(False)
        self._btn_run = QPushButton("3. Запустить (dry-run)")
        self._btn_run.setEnabled(False)
        self._btn_live = QPushButton("4. Живой режим (F8 — стоп)")
        self._btn_live.setEnabled(False)
        self._sender = InputSender()
        self._live: LiveController | None = None
        self._hotkeys = HotkeyController({"f8": self.emergency_stop})
        self._hotkeys.start()
        self._status = QLabel("")
        self._btn_prepare.clicked.connect(self.prepare)
        self._btn_train.clicked.connect(self.start_training)
        self._btn_run.clicked.connect(self.run_dry)
        self._btn_live.clicked.connect(self.toggle_live)
        self._stopped_signal.connect(self._on_live_stopped)

        buttons = QHBoxLayout()
        buttons.addWidget(self._btn_prepare)
        buttons.addWidget(self._btn_train)
        buttons.addWidget(self._btn_run)
        buttons.addWidget(self._btn_live)
        buttons.addStretch(1)

        root = QVBoxLayout(self)
        root.addWidget(self._title)
        root.addLayout(buttons)
        root.addWidget(self._status)
        root.addWidget(self._report, 1)

    def set_project(self, project_id: str, project_name: str) -> None:
        """Switch to a project and clear the previous state."""
        self._project_id = project_id
        self._project_name = project_name
        self._dataset = None
        self._best_checkpoint = None
        self._btn_train.setEnabled(False)
        self._btn_run.setEnabled(False)
        self._title.setText(f"Проект: {project_name}")
        self._report.setPlainText("Нажмите «1. Подготовить датасет», затем «2. Обучить».")

    def prepare(self) -> None:
        """Build the dataset for the active project and show the report."""
        if not self._project_id:
            self._report.setPlainText("Сначала выберите проект на вкладке «Проекты».")
            return
        demo_root = self._data_dir / "demonstrations" / self._project_id
        try:
            ds = build_project_dataset(demo_root, self._validation_split, self._test_split, self._seed)
        except Exception as exc:  # shown in the report, not swallowed
            self._dataset = None
            self._btn_train.setEnabled(False)
            self._report.setPlainText(f"Ошибка подготовки датасета: {type(exc).__name__}: {exc}")
            return
        self._dataset = ds
        summary = ds.summary()
        lines = [f"Датасет проекта «{self._project_name}»", ""]
        for name in ("train", "validation", "test"):
            info = summary["splits"][name]
            lines.append(f"{name}: примеров {info['samples']}, записей {info['recordings']}")
            if info["actions"]:
                lines.append("    действия: " + json.dumps(info["actions"], ensure_ascii=False))
        lines.append("")
        lines.append(f"Пропущено кадров (нет файла): {summary['frames_skipped']}")
        for warning in summary["warnings"]:
            lines.append(f"Предупреждение: {warning}")
        for problem in summary["problems"]:
            lines.append(f"Проблема: {problem}")
        self._report.setPlainText("\n".join(lines))
        # Training needs at least one training sample; otherwise keep it disabled.
        self._btn_train.setEnabled(bool(ds.samples["train"]))

    def start_training(self) -> None:
        """Start training in the background with the active project's dataset."""
        if self._dataset is None or not self._dataset.samples["train"]:
            self._report.setPlainText("Сначала подготовьте датасет (в нём должны быть примеры для обучения).")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        ds = self._dataset
        vocab = build_key_vocab(ds.samples["train"] + ds.samples["validation"] + ds.samples["test"])
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out_dir = self._data_dir / "runs" / (self._project_id or "unknown") / run_name
        cfg = TrainConfig(epochs=10, image_size=(128, 72), seed=self._seed, amp=True)

        self._btn_prepare.setEnabled(False)
        self._btn_train.setEnabled(False)
        self._status.setText(f"Обучение идёт... папка: {out_dir}")
        self._report.setPlainText(f"Запуск обучения: {out_dir}\n")

        self._worker = TrainWorker(ds.samples["train"], ds.samples["validation"], vocab, out_dir, cfg)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, line: str) -> None:
        """Append one epoch line to the report."""
        self._report.appendPlainText(line)

    def _on_done(self, best_path: str) -> None:
        """Training finished: remember the checkpoint and enable the Run button."""
        self._best_checkpoint = Path(best_path)
        self._status.setText("Обучение завершено.")
        self._report.appendPlainText(f"\nЛучший чекпоинт: {best_path}")
        self._btn_prepare.setEnabled(True)
        self._btn_train.setEnabled(True)
        self._btn_run.setEnabled(True)
        self._btn_live.setEnabled(True)

    def toggle_live(self) -> None:
        """Start or stop live control. Start needs an explicit click; F8 always stops."""
        if self._live is not None and self._live.running:
            self.emergency_stop()
            return
        if self._best_checkpoint is None or not self._best_checkpoint.exists():
            self._report.setPlainText("Сначала обучите модель (шаг 2).")
            return
        self._live = LiveController(
            self._best_checkpoint, self._sender, region=None, monitor_index=1, fps=5.0,
        )
        self._live.start()
        self._btn_live.setText("4. Живой режим: ИДЁТ (F8 — стоп)")
        self._status.setText("ЖИВОЙ РЕЖИМ: модель управляет вводом. F8 — аварийная остановка.")

    def emergency_stop(self) -> None:
        """Stop live control now and release held keys. Safe from any thread (F8).

        Only thread-safe work happens here; widget updates go through a signal so
        they run on the Qt thread.
        """
        live = self._live
        self._live = None
        if live is not None:
            live.stop()
        self._sender.emergency_stop()
        self._stopped_signal.emit()

    def _on_live_stopped(self) -> None:
        """Runs on the Qt thread: reset the live button and status."""
        self._btn_live.setText("4. Живой режим (F8 — стоп)")
        self._status.setText("Живой режим остановлен.")

    def run_dry(self) -> None:
        """Dry-run the last trained checkpoint on the test split. Sends no input."""
        if self._best_checkpoint is None or not self._best_checkpoint.exists():
            self._report.setPlainText("Сначала обучите модель (шаг 2).")
            return
        if self._dataset is None:
            self._report.setPlainText("Сначала подготовьте датасет (шаг 1).")
            return
        test = self._dataset.samples["test"] or self._dataset.samples["validation"]
        if not test:
            self._report.setPlainText("В датасете нет примеров для проверки.")
            return
        try:
            preds = predict_samples(self._best_checkpoint, test, threshold=0.5)
            out_dir = self._best_checkpoint.parent / "dry_run"
            summary = write_report(preds, out_dir, threshold=0.5)
        except Exception as exc:  # shown in the report, not swallowed
            self._report.setPlainText(f"Ошибка dry-run: {type(exc).__name__}: {exc}")
            return
        lines = [
            f"Dry-run на {summary['frames']} кадрах (ввод в игру НЕ отправляется)",
            f"Движение мыши: предсказано {summary['mouse_moved_predicted_frames']}, "
            f"записано {summary['mouse_moved_recorded_frames']}, "
            f"совпадение {summary['mouse_moved_agreement']:.1%}",
            f"Клавиши: кадров с предсказанными {summary['frames_with_predicted_keys']}, "
            f"с записанными {summary['frames_with_recorded_keys']}",
            f"Клики: кадров с предсказанными {summary['frames_with_predicted_clicks']}, "
            f"с записанными {summary['frames_with_recorded_clicks']}",
            f"Отчёт: {out_dir}",
        ]
        self._report.setPlainText("\n".join(lines))

    def _on_failed(self, message: str) -> None:
        """Training failed: show the error and re-enable buttons."""
        self._status.setText("Ошибка обучения.")
        self._report.appendPlainText(f"\nОшибка: {message}")
        self._btn_prepare.setEnabled(True)
        self._btn_train.setEnabled(True)



