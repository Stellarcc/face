# -*- coding: utf-8 -*-
"""全量回归：跑所有自检脚本，汇总尾部结果。"""
import os, sys, subprocess, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
env = dict(os.environ)
env["PYTHONPATH"] = ""
env["QT_QPA_PLATFORM"] = "offscreen"

SCRIPTS = ["verify_env.py", "test_m1.py", "test_m2.py",
           "test_gui.py", "test_e2e.py",
           "test_m3_db.py", "test_m3_recognizer.py", "test_m3_enroll.py",
           "test_migrate_pose.py", "test_pose_rules.py",
           "test_roster.py", "test_person_admin.py",
           "test_m4_matcher.py", "test_m4_attend.py",
           "test_liveness.py", "test_bridge.py",
           "test_ui_logic.py"]

lines_out = []
for s in SCRIPTS:
    p = ROOT / "tools" / s
    try:
        cp = subprocess.run([str(PY), str(p)], cwd=str(ROOT), env=env,
                            capture_output=True, timeout=600)
        text = (cp.stdout + b"\n" + cp.stderr).decode("utf-8", "replace")
        tail = [l.strip() for l in text.splitlines()
                if ("通过" in l and "失败" in l) or "合计" in l]
        result = tail[-1] if tail else "(未找到汇总行)"
        code = cp.returncode
    except subprocess.TimeoutExpired:
        result, code = "(超时)", "TIMEOUT"
    lines_out.append(f"[{'OK ' if code == 0 else 'FAIL'}] {s:22s} exit={code}  {result}")

lines_out.append("")
lines_out.append("汇总：")
ok = sum(1 for l in lines_out if l.startswith("[OK "))
lines_out.append(f"  通过脚本 {ok} / {len(SCRIPTS)}")

Path(r"D:\face\_regress.txt").write_text("\n".join(lines_out), encoding="utf-8")
print("\n".join(lines_out))
