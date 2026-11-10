# -*- coding: utf-8 -*-
"""跑 test_ui_logic.py 并把所有输出落盘（绕开 PowerShell 流处理）。"""
import os, sys, runpy, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(ROOT))

LOG = Path(r"D:\face\_ui_dbg.txt")
f = open(LOG, "w", encoding="utf-8")


class Tee:
    def write(self, s):
        f.write(s); f.flush()
    def flush(self):
        f.flush()


sys.stdout = Tee()
sys.stderr = Tee()

try:
    runpy.run_path(str(ROOT / "tools" / "test_ui_logic.py"), run_name="__main__")
except SystemExit as e:
    f.write(f"\n[SystemExit code={e.code}]\n")
except BaseException:
    traceback.print_exc(file=f)
finally:
    f.close()
