import os, sys, time, logging
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from pathlib import Path
from PySide6.QtWidgets import QApplication, QMessageBox
import app.gui.records_tab as rt

out = open("check_out2.txt", "w", encoding="utf-8")

def log(*a):
    print(*a, file=out, flush=True)

logging.basicConfig(level=logging.INFO, stream=out)
app = QApplication([])
QMessageBox.critical = staticmethod(lambda *a, **k: log("CRITICAL:", a[2] if len(a) > 2 else a))
QMessageBox.warning = staticmethod(lambda *a, **k: log("WARNING:", a[2] if len(a) > 2 else a))

from app.database import Database
with Database(Path("data/catalog.sqlite3")) as db:
    p = db.get_project_by_name("test")
log("project:", p["name"] if p else None)
tab = rt.RecordsTab(Path("data/catalog.sqlite3"), Path("data"), "primary", 15, "jpg", None)
tab.set_project(p["id"], p["name"])
tab._start_recording()
if tab._thread is not None:
    tab._thread.failed.connect(lambda m: log("FAILED SIGNAL:", m))
    tab._thread.finished_ok.connect(lambda r: log("FINISHED:", r))
t0 = time.time()
while time.time() - t0 < 5:
    app.processEvents()
    time.sleep(0.05)
th = tab._thread
log("thread running:", th.isRunning() if th else None)
log("status:", tab._status.text())
out.close()
os._exit(0)
