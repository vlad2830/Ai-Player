import os
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication

app = QApplication([])
from app.gui.training_tab import TrainingTab

P = Path("data")
out = open("e2e_check.txt", "w", encoding="utf-8")
tab = TrainingTab(P, 0.15, 0.15, 42)
tab.set_project("973b331d-199d-4afe-8f03-f4ed54de3cb2", "test")
tab.prepare()
out.write(f"after prepare: train_enabled={tab._btn_train.isEnabled()}\n")
tab.start_training()
tab._worker.wait()
app.processEvents()
out.write(f"after train: checkpoint={tab._best_checkpoint} run_enabled={tab._btn_run.isEnabled()}\n")
tab.run_dry()
out.write("REPORT:\n" + tab._report.toPlainText() + "\n")
out.close()
