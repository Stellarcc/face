# -*- coding: utf-8 -*-
"""M3-5 界面逻辑自检（A3-19：**不开摄像头也能跑通回调分支**）。

为什么需要这个文件：
    `test_gui.py` 只验证「控件存在、构造不崩」；
    真正会炸的是**运行到某个分支才执行的那行代码** —— 例如
    `_enroll["step_saved"].values()` 这种，只在有帧进来时才跑，
    `py_compile` 完全测不到（这就是 A3-19 的教训来源）。

本脚本的做法：
    1. 用 QApplication（不需要显示器 —— 用 offscreen 平台插件）
    2. 构造 EnrollPage，**不打开摄像头**
    3. 直接调用按钮回调 / apply_result / describe_result，
       把每一条分支都走一遍
    4. 检查界面文字、按钮可用性、数据库副作用

运行：
    python tools/test_ui_logic.py
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

# ★ 必须在 import PyQt6 之前设 offscreen —— 否则无显示器环境会崩
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from core import config as C
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from repository import (
    attendance_repo as att_repo,
)
from repository import db as rdb, feature_repo, person_repo, photo_repo
from service import enroll_service as ES
from service import person_admin_service as PA
from enroll_page import (
    C_ERR, C_INFO, C_MUTED, C_OK, C_WARN, EnrollPage, describe_result,
)

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  PASS  {name}")
    else:    FAIL += 1; print(f"  FAIL  {name}  {extra}")


# ================================================================
# 第一部分：describe_result 纯函数（不依赖 Qt 实例）
# ================================================================
def test_describe():
    print("\n[1] describe_result 分支覆盖（纯函数）")

    def mk(**kw):
        d = dict(total_done=0, total_quota=5,
                 pose_hint=ES.POSE_GUIDES[0].text,
                 pose_counts={"front": 0, "left": 0, "right": 0})
        d.update(kw)
        return ES.SubmitResult(**d)

    # ── OK（v2.6：文案 `已采 N/5` + 三桶姿态 + 常显「还缺」）──
    d = describe_result(mk(code="OK", accepted=True, message="✅ 已保存 1/5",
                           total_done=1,
                           pose_hint="请正对摄像头，保持自然表情（还差 2 张正脸）",
                           pose_counts={"front": 1, "left": 0, "right": 0}))
    check("OK → 绿字", d["gate_color"] == C_OK, d["gate_color"])
    check("OK → accepted", d["accepted"] is True)
    check("OK → 进度文本", d["saved_text"] == "已采 1/5", d["saved_text"])
    check("OK → 姿态覆盖文本", d["pose_text"] == "正脸 1 · 左 0 · 右 0", d["pose_text"])
    check("OK → 给下一步指令", "正对" in d["hint_text"], d["hint_text"])
    check("★ OK → 常显「还缺」清单",
          d["missing_text"].startswith("还缺：") and "正脸×2" in d["missing_text"],
          d["missing_text"])
    check("★ OK → 槽位计数透传", d["counts"].get("front") == 1, str(d["counts"]))

    # ── DUP ──
    d = describe_result(mk(code="DUP", message="❌ 与已有样本重复（0.97）",
                           total_done=1))
    check("DUP → 橙字", d["gate_color"] == C_WARN, d["gate_color"])
    check("DUP → not accepted", d["accepted"] is False)
    check("DUP → 文案含重复", "重复" in d["gate_text"], d["gate_text"])

    # ── 门控 G0~G5 ──
    reasons = {"G0": "光照不足", "G1": "脸太小(70px)", "G2": "画面模糊(清晰度 30)",
               "G3": "检测到侧脸(倾角 35°)", "G4": "面部姿态异常",
               "G5": "检测置信度不足(0.70)"}
    for code, reason in reasons.items():
        d = describe_result(mk(code=code, message=f"❌ {reason}", action="请开灯"))
        ok = (d["gate_color"] == C_ERR
              and reason in d["gate_text"]
              and "→ 请开灯" in d["gate_text"]
              and d["accepted"] is False)
        check(f"{code} 门控 → 红字+原因+动作", ok, d["gate_text"])

    # 门控无 action 时不该出现悬空的箭头
    d = describe_result(mk(code="G2", message="❌ 画面模糊", action=""))
    check("门控无 action → 无悬空箭头", "→" not in d["gate_text"], d["gate_text"])

    # ── NO_FACE / MULTI_FACE ──
    d = describe_result(mk(code="NO_FACE", n_faces=0))
    check("NO_FACE → 灰字", d["gate_color"] == C_MUTED)
    check("NO_FACE → 文案", "未检测到人脸" in d["gate_text"], d["gate_text"])
    d = describe_result(mk(code="MULTI_FACE", n_faces=2, message="❌ 画面中有 2 张脸"))
    check("MULTI_FACE → 红字", d["gate_color"] == C_ERR)
    check("MULTI_FACE → 文案带脸数", "2 张脸" in d["gate_text"], d["gate_text"])

    # ── 姿态相关码（v2.4 新增：POSE 过渡带 / POSE_FULL / LEGACY）──
    d = describe_result(mk(code="POSE", message="↻ 正在转向…请稳住这个角度"))
    check("★ POSE（过渡带）→ 蓝色，不是报错", d["gate_color"] == C_INFO,
          d["gate_color"])
    d = describe_result(mk(code="POSE_FULL", message="✅ 正脸 已采满"))
    check("POSE_FULL → 橙字（该换姿态了）", d["gate_color"] == C_WARN, d["gate_color"])
    d = describe_result(mk(code="LEGACY", message="⚠️ 旧样本占满", total_done=5,
                           all_done=True,
                           pose_counts={"front": 0, "left": 0, "right": 0}))
    check("LEGACY → 橙字", d["gate_color"] == C_WARN, d["gate_color"])
    check("★ 旧样本占满 5 张 → done 仍为 False", d["done"] is False, str(d["done"]))

    # ── FULL / ERR ──
    # FULL 语义是「已完成」（青/绿），不是红色告警
    d = describe_result(mk(code="FULL", total_done=5, message="✅ 样本已满 5/5",
                           pose_counts={"front": 3, "left": 1, "right": 1}))
    check("FULL → 绿字（已完成语义）", d["gate_color"] == C_OK, d["gate_color"])
    check("FULL → 文案含'满'", "满" in d["gate_text"], d["gate_text"])
    check("FULL → done=True", d["done"] is True)

    d = describe_result(mk(code="ERR", message="❌ 入库失败: xx"))
    check("ERR → 红字", d["gate_color"] == C_ERR, d["gate_color"])

    # ── 未知码 / 空 ──
    d = describe_result(mk(code="", message=""))
    check("空 code → 灰字占位", d["gate_color"] == C_MUTED and d["gate_text"] == "—",
          f"{d['gate_color']} {d['gate_text']}")

    # ── ★ 完成条件 = 姿态配额（正脸3+左1+右1），不是"总数 5" ──
    d = describe_result(mk(total_done=5,
                           pose_counts={"front": 3, "left": 1, "right": 1}))
    check("采满配比 → done=True", d["done"] is True)
    check("采满 → 提示可完成", "完成" in d["hint_text"], d["hint_text"])
    check("★ 采满 → 还缺清单变成「已采满」", "已采满" in d["missing_text"],
          d["missing_text"])
    d = describe_result(mk(total_done=3, pose_counts={"front": 3, "left": 0,
                                                      "right": 0}))
    check("未满 → done=False", d["done"] is False)
    check("★ 未满 → 还缺里点名左右侧", "左" in d["missing_text"]
          and "右" in d["missing_text"], d["missing_text"])

    # ── pose_counts 兜底 ──
    d = describe_result(mk(pose_counts={}))
    check("pose_counts 空 → 占位不崩", d["pose_text"] == "正脸 0 · 左 0 · 右 0",
          d["pose_text"])
    check("pose_counts 空 → 还缺 5 张", "正脸×3" in d["missing_text"],
          d["missing_text"])


# ================================================================
# 第二部分：EnrollPage 真实实例（不打开摄像头）
# ================================================================
def test_page():
    print("\n[2] EnrollPage 构造与回调（offscreen，不开摄像头）")

    app = QApplication.instance() or QApplication(sys.argv)
    det = FaceDetector()
    rec = FaceRecognizer()

    class FakeOverlay:
        def show_message(self, *a): pass
        def stop(self): pass
        def isVisible(self): return False

    logs = []
    page = EnrollPage(det, rec, FakeOverlay(), logs.append)

    # ★★ 关键：把弹窗整体禁掉。
    #    QMessageBox 在 offscreen / 无头环境会**阻塞事件循环**，
    #    直接把自检脚本挂死在第一个弹窗上（第一次跑就卡在 [3]）。
    #    这也是 A3-19 想防的坑：不是语法错，是"运行到才炸"。
    dialogs = []
    page._warn = lambda t, m: dialogs.append(("warn", t, m))
    page._info = lambda t, m: dialogs.append(("info", t, m))
    page._confirm = lambda t, m: dialogs.append(("confirm", t, m)) or True

    check("构造成功", page is not None)
    check("有 student_no 输入框", hasattr(page, "ed_no"))
    check("有姓名输入框", hasattr(page, "ed_name"))
    check("有姿态建议标签", hasattr(page, "lb_hint"))
    check("有姿态覆盖标签", hasattr(page, "lb_pose"))
    check("有「正在录入谁」标签", hasattr(page, "lb_who"))
    check("有进度标签", hasattr(page, "lb_total"))
    check("有门控标签", hasattr(page, "lb_gate"))
    check("★ 有学生名单表格（主列表）", hasattr(page, "table")
          and page.table.columnCount() == 6, str(getattr(page, "table", None)))
    check("★ 表头 = 学号/姓名/院系/样本/状态/操作",
          [page.table.horizontalHeaderItem(i).text() for i in range(6)]
          == ["学号", "姓名", "院系", "样本", "状态", "操作"],
          str([page.table.horizontalHeaderItem(i).text() for i in range(6)]))
    check("★ 有 5 个样本槽位（正脸3 + 左 + 右）", len(page.slots) == 5,
          str(len(page.slots)))
    check("有「添加学生」按钮", hasattr(page, "btn_add"))
    check("★ 有「重新采集」按钮", hasattr(page, "btn_recollect"))
    check("★ 有「放弃本次」按钮", hasattr(page, "btn_abandon"))
    check("★ 已删除旧的「已采集样本」缩略图列表",
          not hasattr(page, "thumb_list"))

    # ★ 性能约定（2026-10-19 实测）：卡片不要挂 QGraphicsDropShadowEffect
    #   —— 卡片里任何一处改字/贴图都会导致**整卡重算阴影**：
    #   ④实时检测卡片 1.8ms → 0.3ms、整页重绘 17.3ms → 8.5ms。
    _shadowed = [w for w in page.findChildren(QWidget)
                 if w.graphicsEffect() is not None]
    check("★ 卡片不挂阴影效果（重绘性能约定）", not _shadowed, str(len(_shadowed)))
    from enroll_page import StatusPillDelegate
    check("★ 「状态」列用胶囊委托（StatusPillDelegate）",
          isinstance(page.table.itemDelegateForColumn(page.COL_STATUS),
                     StatusPillDelegate))
    check("★ 完成录入按钮用 success 样式（绿）",
          page.btn_finish.objectName() == "success", page.btn_finish.objectName())
    check("★ 名单右上角有统计文案",
          "共 " in page.lb_summary.text(), page.lb_summary.text())
    check("有完成按钮", hasattr(page, "btn_finish"))
    check("有本地照片按钮", hasattr(page, "btn_photo"))
    check("★ 已无「下一条指令」按钮（2026-10-15 改版后不再需要）",
          not hasattr(page, "btn_next"))
    check("初始 完成 禁用", page.btn_finish.isEnabled() is False)
    check("初始 svc 为 None", page.svc is None)

    # ── 未开始录入时点按钮：不能崩 ──
    page.finish_enroll()
    check("未开始时点「完成」不崩", True)
    page.stop_capture()
    check("未开始时点「停止」不崩", True)
    page.close_service()
    check("未开始时 close_service 不崩", True)

    # ── 空表单不能开始 ──
    print("\n[3] 表单校验（空学号/姓名必须被拦）")
    page.ed_no.setText("")
    page.ed_name.setText("")
    check("_read_form 空 → None", page._read_form(warn=False) is None)
    page.ed_no.setText("2024001")
    page.ed_name.setText("")
    check("_read_form 只有学号 → None", page._read_form(warn=False) is None)
    page.ed_name.setText("张三")
    check("_read_form 齐全 → 三元组",
          page._read_form(warn=False) == ("2024001", "张三", ""),
          str(page._read_form(warn=False)))
    # warn=True 时会走弹窗（已被打桩记录）
    dialogs.clear()
    page.ed_name.setText("")
    page._read_form(warn=True)
    check("warn=True 时弹了警告", any(d[0] == "warn" for d in dialogs), str(dialogs))
    page.ed_name.setText("张三")
    dialogs.clear()

    # ── 用临时库接管服务，走完整流程 ──
    print("\n[4] _begin_service + apply_result 全流程（临时库）")
    TMP = Path(tempfile.mkdtemp())
    C.PHOTOS_DIR = TMP / "photos"
    C.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

    real_conn = rdb.connect(TMP / "ui.db")
    # ★ v2.6：名单用独立连接 → 让页面读临时库（下面的删除/清空也作用在临时库上）
    page.use_conn(real_conn)
    orig_init = ES.EnrollService.__init__

    def patched_init(self, *, detector=None, recognizer=None, conn=None,
                     own_conn=None, save_photos=True):
        orig_init(self, detector=detector, recognizer=recognizer,
                  conn=real_conn, own_conn=False, save_photos=save_photos)

    ES.EnrollService.__init__ = patched_init
    try:
        page.ed_no.setText("2024001")
        page.ed_name.setText("张三")
        page.ed_dept.setText("计算机")
        page._begin_service(("2024001", "张三", "计算机"))

        check("服务已启动", page.svc is not None and page.svc.active)
        check("表单被锁", page.ed_no.isReadOnly() and page.ed_name.isReadOnly())
        check("★ 未采满 → 完成按钮禁用（v2.6 完成条件＝姿态配额）",
              not page.btn_finish.isEnabled())
        check("库里有 person", person_repo.exists(real_conn, "2024001"))
        check("界面显示 0/5", "0/5" in page.lb_total.text(), page.lb_total.text())
        check("★ 名单里出现该生（主从联动）",
              any(r.student_no == "2024001" for r in page._roster),
              str([r.student_no for r in page._roster]))

        # ── [5] 用打桩识别器精确控制，走遍所有 apply_result 分支 ──
        print("\n[5] apply_result 各分支 + 采样计数联动")
        base_f = _unit(np.random.RandomState(1).rand(128))

        class FakeRec:
            def __init__(self):
                self.seq = [base_f]
                self.i = 0
            def feature(self, img, lm):
                f = self.seq[self.i % len(self.seq)]
                self.i += 1
                return f
            def align(self, img, lm):
                return np.full((112, 112, 3), 128, np.uint8)
        page.svc.recognizer = FakeRec()
        page.svc.detector = det

        C.reload_for_test(**{"Quality.SCORE_MIN": 0.5})
        img = _synth()

        # 1) 正常入库 → 缩略图应增加、进度应更新
        r = page.svc.submit_frame(img)
        page.apply_result(r)
        check("入库后绿字", C_OK in page.lb_gate.styleSheet(), page.lb_gate.styleSheet())
        check("入库后进度 1/5", "1/5" in page.lb_total.text(), page.lb_total.text())
        check("入库后姿态计数", "正脸 1" in page.lb_pose.text(), page.lb_pose.text())
        check("入库后「正在采集谁」有值", "张三" in page.lb_who.text(), page.lb_who.text())
        check("★ 入库后第 1 个槽位点亮", page.slots[0]._filled is True)
        check("★ 左/右槽位仍为空",
              page.slots[3]._filled is False and page.slots[4]._filled is False)
        check("★ 常显「还缺」点名左右侧",
              "左" in page.lb_missing.text() and "右" in page.lb_missing.text(),
              page.lb_missing.text())

        # 2) 无人脸
        r = page.svc.submit_frame(np.full((480, 640, 3), 128, np.uint8))
        page.apply_result(r)
        check("无人脸 → 灰字", C_MUTED in page.lb_gate.styleSheet())
        check("无人脸 → 文案", "未检测到人脸" in page.lb_gate.text(), page.lb_gate.text())
        check("无人脸不改进度", "1/5" in page.lb_total.text())
        check("无人脸不改槽位", page.slots[0]._filled is True)

        # 3) 多人
        multi = np.hstack([_synth(640, 480), _synth(640, 480)])
        r = page.svc.submit_frame(multi)
        page.apply_result(r)
        check("多人 → 红字", C_ERR in page.lb_gate.styleSheet())
        check("多人 → 文案带脸数", "张脸" in page.lb_gate.text(), page.lb_gate.text())

        # 4) 去重
        page.svc.recognizer.seq = [base_f]     # 与已入库完全相同 → DUP
        r = page.svc.submit_frame(img)
        page.apply_result(r)
        check("去重 → 橙字", C_WARN in page.lb_gate.styleSheet(), page.lb_gate.styleSheet())
        check("去重 → 文案含重复", "重复" in page.lb_gate.text(), page.lb_gate.text())

        # 5) 门控失败（真阈值下的合成脸 → G5）
        C.reload_for_test(**{"Quality.SCORE_MIN": 0.85})
        r = page.svc.submit_frame(img)
        page.apply_result(r)
        check("门控失败 → 红字", C_ERR in page.lb_gate.styleSheet(),
              page.lb_gate.styleSheet())
        check("门控失败 → 含动作", "→" in page.lb_gate.text(), page.lb_gate.text())
        C.reload_for_test(**{"Quality.SCORE_MIN": 0.5})

        # ── [6] ★ v2.4 姿态配额：正脸3 + 左1 + 右1，三桶齐才自动完成 ──
        #   旧版是"任意 5 张"；现在每桶封顶 —— 正脸收满 3 张后再给正脸会被拒，
        #   必须真的转出左/右脸才可能完成。
        print("\n[6] 姿态配额采集（正脸3 + 左1 + 右1）")
        page.svc.recognizer.seq = [_unit(np.random.RandomState(10 + i).rand(128))
                                   for i in range(5)]
        # 已有 1 张正脸；再补 2 张正脸 → 正脸桶满 3
        for k in range(2):
            rr = page.svc.submit_frame(img, [_pose_row(0.0)])
            page.apply_result(rr)
            check(f"第{k + 2}张正脸入库", rr.accepted, f"{rr.code} {rr.message}")
        check("已存 3 张", page.svc.total_saved == 3, str(page.svc.total_saved))
        check("界面显示 3/5", "3/5" in page.lb_total.text(), page.lb_total.text())

        rr = page.svc.submit_frame(img, [_pose_row(0.0)])
        page.apply_result(rr)
        check("★ 正脸超额 → POSE_FULL（不再无限堆正脸）", rr.code == "POSE_FULL",
              f"{rr.code} {rr.message}")

        rr = page.svc.submit_frame(img, [_pose_row(0.09)])
        page.apply_result(rr)
        check("★ 过渡带 → POSE 且不入库",
              rr.code == "POSE" and page.svc.total_saved == 3, f"{rr.code}")

        rr = page.svc.submit_frame(img, [_pose_row(-0.16)])
        page.apply_result(rr)
        check("左侧脸入库", rr.accepted and page.svc.total_saved == 4,
              f"{rr.code} {page.svc.total_saved}")

        rr = page.svc.submit_frame(img, [_pose_row(0.16)])
        page.apply_result(rr)
        check("★ 右侧脸入库 → 5/5", rr.accepted and page.svc.total_saved == 5,
              f"{rr.code} {page.svc.total_saved}")
        check("all_done 标记", rr.all_done is True)
        check("界面提示可完成", "完成" in page.lb_hint.text(), page.lb_hint.text())
        check("★ 5 个槽位全部点亮", all(s._filled for s in page.slots),
              str([s._filled for s in page.slots]))
        check("★ 采满 → 完成按钮启用", page.btn_finish.isEnabled())

        rr = page.svc.submit_frame(img, [_pose_row(0.0)])   # 第 6 张 → FULL
        page.apply_result(rr)
        check("第6张 → FULL 绿字", rr.code == "FULL"
              and C_OK in page.lb_gate.styleSheet(),
              f"{rr.code} {page.lb_gate.styleSheet()}")

        # ── [6.5] ★「停止」必须结束录入服务 ──
        #   这是用户报的「录完一个人再录下一个，外人一进镜头就被捕捉」的根因：
        #   旧实现 stop_capture 只停摄像头、不清 svc → 服务仍在为**上一个 person**
        #   采集，下一个人一进画面就被存进上一个人的库。
        print("\n[6.5] ★ stop_capture 必须结束 svc（防串人 / 用户报障根因）")
        svc_alive = page.svc
        check("停止前 svc active", svc_alive is not None and svc_alive.active)
        n_before_stop = svc_alive.total_saved
        page.stop_capture()
        check("★ 停止后 svc 被清空", page.svc is None)
        check("★ 原 svc 已 inactive", svc_alive.active is False)
        check("★ 停止后表单解锁", not page.ed_no.isReadOnly())
        check("★ 停止不删已入库样本（采集即入库语义）",
              feature_repo.count(real_conn, 1) == n_before_stop,
              f"{feature_repo.count(real_conn, 1)} vs {n_before_stop}")
        # 再点「开始录入」时不该复用旧服务（已清空 → 会新建）
        check("★ 停止后 lb_who 复位", page.lb_who.text() == "—", page.lb_who.text())
        check("★ 停止后 完成按钮禁用", not page.btn_finish.isEnabled())
        check("★ 停止后 槽位清空", not any(s._filled for s in page.slots))

        # ── [7] 本地照片（换一个新学号；svc 已在 [6.5] 停止）──
        print("\n[7] pick_local_photo 的底层路径（submit_image_file）")
        page.ed_no.setText("2024002")
        page.ed_name.setText("李四")
        page._begin_service(("2024002", "李四", ""))
        p = TMP / "本地照片.jpg"
        _write(p, img)
        page.svc.recognizer.seq = [_unit(np.random.RandomState(77).rand(128))]
        r = page.svc.submit_image_file(p)
        page.apply_result(r)
        check("本地照片入库", r.accepted, f"{r.code} {r.message}")
        check("本地照片后进度 1/5", "1/5" in page.lb_total.text(), page.lb_total.text())
        r = page.svc.submit_image_file(TMP / "不存在.jpg")
        page.apply_result(r)
        check("坏路径 → ERR 红字",
              r.code == "ERR" and C_ERR in page.lb_gate.styleSheet(),
              f"{r.code} {page.lb_gate.styleSheet()}")

        # ── [8] 完成录入 ──
        print("\n[8] finish_enroll")
        n_kept = page.svc.total_saved
        pid_cur = page.svc.person_id
        page.finish_enroll()
        check("finish 后 svc 清空", page.svc is None)
        check("finish 后表单解锁", not page.ed_no.isReadOnly())
        check("finish 后按钮禁用", not page.btn_finish.isEnabled())
        check("样本留在库里", feature_repo.count(real_conn, pid_cur) == n_kept,
              f"{feature_repo.count(real_conn, pid_cur)} vs {n_kept}")
        check("照片记录在库里",
              len(photo_repo.list_photos(real_conn, pid_cur)) == n_kept,
              str(len(photo_repo.list_photos(real_conn, pid_cur))))

        # ── [9] 追加模式：同学号再录入 ──
        print("\n[9] 同学号再录入（追加模式）")
        page.ed_no.setText("2024001")
        page.ed_name.setText("张三")
        page._begin_service(("2024001", "张三", "计算机"))
        check("追加模式 svc 活着", page.svc is not None and page.svc.active)
        check("进度显示已有 5 张", "5/5" in page.lb_total.text(), page.lb_total.text())
        check("★ 名单里该生显示「已满」",
              any(r.student_no == "2024001" and r.is_complete for r in page._roster),
              str([(r.student_no, r.sample_text) for r in page._roster]))
        check("★ 已采满 → 完成按钮可用", page.btn_finish.isEnabled())
        check("★ 5 个槽位按库里的姿态回填",
              sum(1 for s in page.slots if s._filled) == 5,
              str([s._filled for s in page.slots]))

        # ── [10] close_service（窗口关闭）──
        print("\n[10] close_service")
        page.close_service()
        check("close_service 后 svc 为 None", page.svc is None)

        # ── [10.5] ★ 名单管理（v2.6 新布局）：添加 / 选中联动 / 删除 / 重新采集 ──
        print("\n[10.5] 名单管理：添加 · 选中联动 · 删除 · 重新采集")
        dialogs.clear()
        page.add_student()
        check("★ 添加学生 → 表单可编辑", not page.ed_no.isReadOnly())
        check("添加学生 → 保存按钮可用", page.btn_save.isEnabled())
        page.ed_no.setText("2024888")
        page.ed_name.setText("王五")
        page.ed_dept.setText("软件")
        page.save_student()
        check("★ 保存学生 → 进名单", person_repo.exists(real_conn, "2024888"))
        check("★ 保存后自动选中该生", page._sel_no == "2024888", page._sel_no)
        check("★ 保存后表单转只读", page.ed_no.isReadOnly())

        dialogs.clear()
        page.add_student()
        page.ed_no.setText("2024888")
        page.ed_name.setText("重复号")
        page.save_student()
        check("★ 学号重复 → 提示「已存在」且不新建",
              any(d[0] == "warn" and "已存在" in d[1] for d in dialogs), str(dialogs))

        page.refresh_roster()
        idx = page._row_index("2024001")
        check("名单里能找到 2024001", idx >= 0, str(idx))
        page.table.selectRow(idx)
        check("★ 选中行 → 模式=selected", page._mode == "selected", page._mode)
        check("★ 选中行 → 表单回填姓名", page.ed_name.text() == "张三",
              page.ed_name.text())
        check("★ 选中行 → 表单只读", page.ed_name.isReadOnly())
        check("★ 表格行数与名单一致", page.table.rowCount() == len(page._roster),
              f"{page.table.rowCount()} vs {len(page._roster)}")

        n_before = feature_repo.count(real_conn, 1)
        check("重新采集前有样本", n_before > 0, str(n_before))
        page.recollect()
        check("★ 重新采集 → 样本清空", feature_repo.count(real_conn, 1) == 0)
        check("★ 重新采集 → 档案保留", person_repo.exists(real_conn, "2024001"))
        check("★ 清空后名单显示未采集",
              any(r.student_no == "2024001" and r.n_total == 0
                  for r in page._roster),
              str([(r.student_no, r.sample_text) for r in page._roster]))

        pid_w = page._row_of("2024888").person_id
        att_repo.mark(real_conn, pid_w, "2026-10-19-AM")
        check("删除前有考勤", att_repo.count_by_person(real_conn, pid_w) == 1)
        page.delete_person("2024888")
        check("★ 删除 → 档案没了", not person_repo.exists(real_conn, "2024888"))
        check("★ 删除 → 考勤一起删（不留孤魂）",
              att_repo.count_by_person(real_conn, pid_w) == 0)

        # ── [10.55] ★ 停用 / 启用（软删除，可逆）───────────────
        #   与「删除」的关键区别：停用只让他不参与识别，样本/考勤全保留。
        print("\n[10.55] 停用 / 启用（软删除，可逆）")
        page.refresh_roster()
        idx = page._row_index("2024001")
        page.table.selectRow(idx)

        w = page.table.cellWidget(idx, page.COL_OP)
        btns = w.findChildren(QPushButton) if w is not None else []
        check("★ 操作列有两个按钮（停用 + 删除）", len(btns) == 2,
              str([b.text() for b in btns]))
        check("★ 启用中的行显示「停用」", any(b.text() == "停用" for b in btns),
              str([b.text() for b in btns]))

        n_att_before = att_repo.count_by_person(real_conn, 1)
        attr_before = feature_repo.count(real_conn, 1)
        dialogs.clear()
        page.toggle_active("2024001")
        check("★ 停用后库里 face_status = disabled",
              PA.get_person(real_conn, "2024001").face_status == "disabled",
              str(PA.get_person(real_conn, "2024001").face_status))
        r_off = page._row_of("2024001")
        check("★ 表格状态列显示「已停用」",
              r_off is not None and r_off.status_text == "已停用",
              r_off.status_text if r_off else "None")
        check("★ 停用的人 can_capture = False",
              r_off is not None and r_off.can_capture is False)
        check("★ 停用不动样本（保留 %d 张）" % attr_before,
              feature_repo.count(real_conn, 1) == attr_before,
              str(feature_repo.count(real_conn, 1)))
        check("★ 停用不动考勤（保留 %d 条）" % n_att_before,
              att_repo.count_by_person(real_conn, 1) == n_att_before,
              str(att_repo.count_by_person(real_conn, 1)))

        idx = page._row_index("2024001")
        w = page.table.cellWidget(idx, page.COL_OP)
        btns = w.findChildren(QPushButton) if w is not None else []
        check("★ 停用后按钮变「启用」", any(b.text() == "启用" for b in btns),
              str([b.text() for b in btns]))

        # 停用的人不允许采集（否则采了也进不了 gallery，纯属白费）
        dialogs.clear()
        page.table.selectRow(idx)
        page.start_capture()
        check("★ 停用的人点「开始采集」→ 提示已停用",
              any("已停用" in d[1] for d in dialogs), str(dialogs))
        check("★ 停用的人不会启动服务",
              page.svc is None or not page.svc.active)

        # 启用恢复
        dialogs.clear()
        page.toggle_active("2024001")
        check("★ 启用后 face_status = active",
              PA.get_person(real_conn, "2024001").face_status == "active")
        check("★ 启用后状态不再显示「已停用」",
              page._row_of("2024001").status_text != "已停用",
              page._row_of("2024001").status_text)

        # 放弃本次录入 = 回滚本次新增（新人 0 张 / 老人不误删）
        print("\n[10.6] 放弃本次录入 = 回滚本次新增")
        page.refresh_roster()
        page.ed_no.setText("2024777")
        page.ed_name.setText("赵六")
        page._begin_service(("2024777", "赵六", ""))
        page.svc.recognizer.seq = [_unit(np.random.RandomState(5).rand(128))]
        C.reload_for_test(**{"Quality.SCORE_MIN": 0.5})
        rr = page.svc.submit_frame(img, [_pose_row(0.0)])
        page.apply_result(rr)
        pid_z = page.svc.person_id
        check("新人采到 1 张", feature_repo.count(real_conn, pid_z) == 1)
        page.abandon_session()
        check("★ 放弃 → 新增样本回滚到 0", feature_repo.count(real_conn, pid_z) == 0)
        check("★ 放弃后该新人档案被清掉（不留空壳）",
              not person_repo.exists(real_conn, "2024777"))
        check("放弃后 svc 结束", page.svc is None)

        # ── [11] 拦截统计与「没有样本」解释（诊断回归）──
        #   背景：实机录入曾弹「没有样本 / 一张都没录进去」，
        #   但界面每帧提示一闪而过，事后查不出是被谁拦的。
        #   现在 service 累计逐帧 code，界面据此给出具体原因与建议。
        print("\n[11] 拦截统计 / 没有样本解释")
        svc = ES.EnrollService(detector=page.detector,
                               recognizer=page.recognizer)
        svc._conn = real_conn
        svc._own_conn = False
        svc.save_photos = False
        svc.begin("2024099", "诊断同学", "测试系")
        check("初始统计为空", svc.code_counts == {} and svc.total_frames == 0)

        # 直接计数：模拟被各类 gate 拦下（不真跑检测，测统计本身）
        for code in ("G5", "G5", "G5", "DUP", "NO_FACE"):
            svc._merge(ES.SubmitResult(code=code, message=f"mock {code}"))
        cc = svc.code_counts
        check("统计按 code 归并", cc.get("G5") == 3 and cc.get("DUP") == 1
              and cc.get("NO_FACE") == 1, str(cc))
        check("total_frames 汇总正确", svc.total_frames == 5, str(svc.total_frames))
        s = svc.summarize_rejections()
        check("汇总句含总数", "共 5 帧" in s, s)
        check("汇总句主因排最前（G5 帧数最多）", s.index("检测置信度不足") < s.index("与已有样本重复"),
              s)

        # _explain_no_sample：把统计翻成人话 + 建议
        txt = page._explain_no_sample({"G5": 80, "NO_FACE": 20})
        check("解释含总帧数", "100 帧" in txt, txt)
        check("解释含主因建议（置信度）", "置信度" in txt, txt)
        check("解释含次要原因", "人脸" in txt, txt)
        check("解释按占比排序（G5 在前）",
              txt.index("置信度") < txt.index("没检测到人脸"), txt)
        empty_txt = page._explain_no_sample({})
        check("无统计时给可执行提示", "开始采集" in empty_txt, empty_txt)

        # 空 code（fresh_result）不该被计入统计
        svc._merge(ES.SubmitResult(code="", message=""))
        check("空 code 不计入统计", svc.total_frames == 5, str(svc.total_frames))
        svc.abort()

        # code_counts 返回副本：改它不影响内部
        svc2 = ES.EnrollService(detector=page.detector, recognizer=page.recognizer)
        svc2._conn = real_conn; svc2._own_conn = False
        svc2.begin("2024098", "副本同学", "测试系")
        svc2._merge(ES.SubmitResult(code="G1", message="x"))
        d = svc2.code_counts
        d["G1"] = 999
        check("code_counts 是副本（外部改动不污染）", svc2.code_counts.get("G1") == 1,
              str(svc2.code_counts))
        svc2.abort()

    finally:
        ES.EnrollService.__init__ = orig_init
        rdb.close(real_conn)
        C.reload_for_test(**{"Quality.SCORE_MIN": 0.85})
        shutil.rmtree(TMP, ignore_errors=True)


# ================================================================
# M4：识别页 describe_result 分支覆盖（纯函数，不依赖 Qt 实例）
# ================================================================
def test_recognize_describe():
    print("\n[12] 识别页 describe_result 分支覆盖（M4 纯函数）")
    from service import attend_service as AS
    from recognize_page import describe_result as rd

    def mk(**kw):
        d = dict(session_key="2026-10-14-AM")
        d.update(kw)
        return AS.AttendResult(**d)

    # ── 识别 + 新打卡 ──
    d = rd(mk(code="OK", person_id=3, name="张明", student_no="202311619",
              similarity=0.912, runner_up_sim=0.20, gap=0.712,
              confidence="sure", marked=True, marked_at="09:12:33", n_persons=7))
    check("OK → 标题是姓名", d["title"].startswith("张明"), d["title"])
    check("OK → 标题带学号", "202311619" in d["title"], d["title"])
    check("OK → 绿字", d["title_color"] == "#0a0", d["title_color"])
    check("OK → 明细含相似度", "0.912" in d["detail"], d["detail"])
    check("OK → 明细含置信度中文", "确定" in d["detail"], d["detail"])
    check("OK → 状态是新记打卡", "新记一次打卡" in d["status"], d["status"])
    check("OK → can_confirm 关（已打卡）", d["can_confirm"] is False)
    check("OK → marked=True", d["marked"] is True)

    # ── 本时段已记录 ──
    d = rd(mk(code="ALREADY", person_id=3, name="张明", similarity=0.88,
              confidence="likely", marked_at="09:12:33"))
    check("ALREADY → 标题仍是姓名", d["title"].startswith("张明"), d["title"])
    check("ALREADY → 状态是青色提示", d["status_color"] == "#068", d["status_color"])
    check("ALREADY → marked=False", d["marked"] is False)
    check("ALREADY → 不给人工确认按钮", d["can_confirm"] is False)

    # ── ★ 已打卡 → 免掉活体动作，必须**说出原因**（问题 16，用户实测"没活体"）──
    d = rd(mk(code="ALREADY", person_id=3, name="张明", marked_at="09:12:33",
              message="ℹ️ 张明 本时段已于 09:12:33 记录", liveness_skipped=True))
    check("★ 被免掉活体 → 状态里写明「不再要求活体动作」",
          "不再要求活体动作" in d["status"], d["status"])
    check("状态里的 ℹ️ 不重复", d["status"].count("ℹ️") == 1, d["status"])
    d2 = rd(mk(code="ALREADY", person_id=3, name="张明", marked_at="09:12:33",
               message="ℹ️ 张明 本时段已于 09:12:33 记录"))
    check("没被跳过时不多这句话", "不再要求" not in d2["status"], d2["status"])

    # ── 未识别（拒识）──
    d = rd(mk(code="UNKNOWN", similarity=0.15, confidence="none", n_persons=7))
    check("UNKNOWN → 标题未识别", d["title"] == "未识别", d["title"])
    check("UNKNOWN → 红字", d["title_color"] == "#c00", d["title_color"])
    check("UNKNOWN → 状态未写入考勤", "未写入" in d["status"], d["status"])

    # ── 活体：动作指令 + ★ 进度「台阶化」（2026-10-16）───────────────
    from core.liveness import LivenessState

    d = rd(mk(code="LIVENESS", n_faces=1,
              liveness=LivenessState(passed=False, challenge="left",
                                     challenge_cn="请向左转头 ←",
                                     hint="请向左转头 ←", progress=0.53)))
    check("LIVENESS → 大字就是动作指令", "向左转头" in d["title"], d["title"])
    check("LIVENESS → 标题蓝色", d["title_color"] == "#06c", d["title_color"])
    check("LIVENESS → 状态行说明防翻拍", "活体" in d["status"], d["status"])
    check("LIVENESS → 不写考勤", d["marked"] is False)

    # ★ 守卫：进度必须**按 20% 台阶**显示。
    #   理由：progress 每帧都在变，逐 1% 显示 = 每帧 setText → 布局抖动
    #   → 预览区跟着 resize（用户 2026-10-16 反馈"识别时变卡/闪"）。
    _pcts = []
    for _p in (0.00, 0.11, 0.19, 0.21, 0.39, 0.41, 0.99, 1.00):
        _txt = rd(mk(code="LIVENESS", liveness=LivenessState(
            passed=False, progress=_p)))["detail"]
        _pcts.append(int(_txt.split("动作进度 ")[1].split("%")[0]))
    check("★ 活体进度按 20% 台阶显示（不是逐 1%）",
          _pcts == [0, 0, 0, 20, 20, 40, 80, 100], str(_pcts))
    check("UNKNOWN → 不给人工确认按钮", d["can_confirm"] is False)
    check("UNKNOWN → identified=False", d["identified"] is False)

    # ── 相似脸：需人工确认（A4-11）──
    d = rd(mk(code="UNCERTAIN", person_id=5, name="李雷", similarity=0.62,
              runner_up_sim=0.58, gap=0.04, confidence="likely", uncertain=True))
    check("★ UNCERTAIN → 出现在标题（带 ？）", d["title"].startswith("？"), d["title"])
    check("★ UNCERTAIN → can_confirm=True（A4-11 兜底出口）", d["can_confirm"] is True)
    check("UNCERTAIN → 状态提示疑似张冠李戴", "疑似" in d["status"], d["status"])
    check("★ UNCERTAIN → 明细对 gap 加警告标记", "⚠️" in d["detail"], d["detail"])
    check("UNCERTAIN → marked=False", d["marked"] is False)

    # ── gap 足够大时不加警告 ──
    d = rd(mk(code="OK", person_id=5, name="李雷", similarity=0.80,
              runner_up_sim=0.20, gap=0.60, confidence="likely", marked=True))
    check("gap 大 → 明细无警告标记", "⚠️" not in d["detail"], d["detail"])

    # ── 门控失败 ──
    for code in ("G0", "G1", "G2", "G3", "G4", "G5"):
        d = rd(mk(code=code, message=f"❌ {code}", action="调整"))
        check(f"{code} → 标题是画面质量不合格",
              d["title"] == "画面质量不合格", d["title"])
    check("G2 → 红字", rd(mk(code="G2"))["title_color"] == "#c00")

    # ── 无脸 / 多人 ──
    d = rd(mk(code="NO_FACE", message="请进入画面"))
    check("NO_FACE → 标题请进入画面", d["title"] == "请进入画面", d["title"])
    check("NO_FACE → 灰字", d["title_color"] == "#888", d["title_color"])
    check("NO_FACE → 不给人工确认", d["can_confirm"] is False)
    d = rd(mk(code="MULTI_FACE", message="⚠️ 画面中有 2 张脸"))
    check("MULTI_FACE → 标题不止一个人", "不止一个" in d["title"], d["title"])

    # ── 空库 ──
    d = rd(mk(code="EMPTY", message="❌ 库里还没有样本"))
    check("EMPTY → 标题库里还没有人", "没有" in d["title"], d["title"])
    check("EMPTY → 不给人工确认", d["can_confirm"] is False)

    # ── 出错 / 初始态 ──
    d = rd(mk(code="ERR", message="❌ 识别出错"))
    check("ERR → 标题出错了", d["title"] == "出错了", d["title"])
    d = rd(mk())
    check("空 code → 标题 —", d["title"] == "—", d["title"])
    check("空 code → 明细 —", d["detail"] == "—", d["detail"])

    # ── can_confirm 的精确条件（只有「识别出人 + 没打卡 + UNCERTAIN」）──
    check("★ 识别出人但已打卡 → 不给补记",
          rd(mk(code="OK", person_id=1, name="X", marked=True,
                similarity=0.8))["can_confirm"] is False)
    check("★ 未识别出人 → 不给补记",
          rd(mk(code="UNCERTAIN", person_id=None))["can_confirm"] is False)

    # ── ★ 多脸主脸识别提示（2026-10-15 新增）──
    #   多脸不再是错误：只告知「按哪张脸认的」
    d = rd(mk(code="OK", person_id=3, name="张明", similarity=0.9, gap=0.6,
              n_faces=2, marked=True))
    check("★ 多脸+认出人 → multi_note 提示按最大脸识别",
          "还有 1 张脸" in d["multi_note"], d["multi_note"])
    check("★ 多脸 → 明细里带脸数", "2 张脸" in d["detail"], d["detail"])
    d = rd(mk(code="UNKNOWN", n_faces=3, similarity=0.1))
    check("多脸+没认出 → multi_note 说明按最大脸也没认出",
          "没认出来" in d["multi_note"], d["multi_note"])
    d = rd(mk(code="OK", person_id=3, name="张明", similarity=0.9, n_faces=1))
    check("单脸 → 无 multi_note", d["multi_note"] == "", repr(d["multi_note"]))
    check("单脸 → 明细无脸数", "张脸" not in d["detail"], d["detail"])
    d = rd(mk(code="NO_FACE", n_faces=0))
    check("无脸 → 无 multi_note", d["multi_note"] == "", repr(d["multi_note"]))


def test_recognize_page():
    """构造识别页并走一遍回调（不开摄像头）。"""
    print("\n[13] 识别页实例：构造 + 回调（不当机）")
    from core.detector import FaceDetector
    from core.recognizer import FaceRecognizer
    try:
        det = FaceDetector()
        rec = FaceRecognizer()
    except Exception as exc:
        check("模型可加载（跳过实例测试）", False, str(exc))
        return

    from recognize_page import RecognizePage
    from loading import LoadingOverlay
    from service import attend_service as AS

    logs = []
    page = RecognizePage(det, rec, LoadingOverlay(), logs.append)
    check("识别页构造成功", page is not None)
    check("默认无服务", page.svc is None)
    check("开始按钮可用", page.btn_start.isEnabled())
    check("停止按钮禁用", not page.btn_stop.isEnabled())
    check("补记按钮默认禁用", not page.btn_confirm.isEnabled())

    # ★ 2026-10-19（问题 16）：卡片里要能看到"这次为什么没让我做动作"，
    #   并且要有一个"想再看一次活体"的入口。
    check("★ 有「重新校验活体」按钮", hasattr(page, "btn_relive"))
    page.relive()
    check("无服务时点「重新校验活体」不崩", True)
    check("无服务时会提示先开始识别",
          any("开始识别" in s for s in logs), str(logs[-3:]))

    # apply_result 各分支不崩
    for code, kw in [("NO_FACE", {}), ("UNKNOWN", {"similarity": 0.1}),
                     ("EMPTY", {}), ("ERR", {}),
                     ("OK", {"person_id": 1, "name": "甲", "marked": True,
                             "similarity": 0.9, "marked_at": "10:00:00"}),
                     ("UNCERTAIN", {"person_id": 1, "name": "甲",
                                    "similarity": 0.6, "gap": 0.02}),
                     ("ALREADY", {"person_id": 1, "name": "甲", "marked_at": "10:00:00"}),
                     ("MULTI_FACE", {"n_faces": 2})]:
        r = AS.AttendResult(code=code, **kw)
        try:
            page.apply_result(r)
            ok = True
        except Exception as exc:
            ok = False
            check(f"apply_result({code}) 不崩", False, repr(exc))
        if ok:
            check(f"apply_result({code}) 不崩", True)

    # ★ 回归守卫：_set_text 必须"只在变化时 setText"
    #   （2026-10-16 预览区「闪黑」的根治手段：每帧无脑 setText 会触发
    #    QLabel 重排 → QSplitter 微调 → 左侧预览 resize → 闪黑）
    from recognize_page import _set_text
    from PyQt6.QtWidgets import QLabel

    class _CountingLabel(QLabel):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def setText(self, t):       # noqa: N802
            self.calls += 1
            super().setText(t)

    lab = _CountingLabel()
    lab.calls = 0                   # 排除构造期可能的内部调用
    _set_text(lab, "abc")
    _set_text(lab, "abc")
    _set_text(lab, "abc")
    check("★ _set_text 相同文本只写 1 次", lab.calls == 1, str(lab.calls))
    _set_text(lab, "xyz")
    check("★ _set_text 变化时才再写", lab.calls == 2, str(lab.calls))
    check("_set_text 文本正确", lab.text() == "xyz", lab.text())

    # ★ 回归守卫：多脸标签语义
    #   （2026-10-16 修订：「背景」(橙框) → 「非识别对象」(灰框)）
    from recognize_page import face_labels

    _gf, _lbs, _cols = face_labels(3, 1)
    check("★ 多脸：主脸标「识别对象」", _lbs[1] == "识别对象", str(_lbs))
    check("★ 多脸：其余脸标「非识别对象」",
          _lbs[0] == "非识别对象" and _lbs[2] == "非识别对象", str(_lbs))
    check("★ 多脸：其余脸用**灰**框（不是质量告警橙）",
          _cols[0] == C.Detect.COLOR_BOX_SKIP
          and _cols[2] == C.Detect.COLOR_BOX_SKIP, str(_cols))
    check("★ 多脸：主脸用绿框", _cols[1] == C.Detect.COLOR_BOX, str(_cols[1]))
    check("★ 不再出现「背景」字样", all("背景" not in x for x in _lbs), str(_lbs))
    check("多脸：灰 ≠ 橙", C.Detect.COLOR_BOX_SKIP != C.Detect.COLOR_BOX_LOW)
    _gf1, _lbs1, _cols1 = face_labels(1, 0)
    check("单脸：无标签 + 绿框",
          _lbs1 == [""] and _cols1 == [C.Detect.COLOR_BOX], f"{_lbs1} {_cols1}")
    _gf0, _lbs0, _cols0 = face_labels(0, -1)
    check("无脸：三个列表都为空", _gf0 == [] and _lbs0 == [] and _cols0 == [])
    _gfn, _lbsn, _colsn = face_labels(2, -1)
    check("多脸但主脸未定(primary=-1)：都不标",
          all(x == "" for x in _lbsn), str(_lbsn))

    # UNCERTAIN 时补记按钮亮起，但无服务时点击不崩
    page.apply_result(AS.AttendResult(code="UNCERTAIN", person_id=1, name="甲",
                                      similarity=0.6, gap=0.02))
    check("★ UNCERTAIN → 补记按钮亮起", page.btn_confirm.isEnabled())
    try:
        page.confirm_manual()          # svc is None → 应安静返回
        check("confirm_manual 无服务时不崩", True)
    except Exception as exc:
        check("confirm_manual 无服务时不崩", False, repr(exc))

    # reload_gallery 无服务时不崩
    try:
        page.reload_gallery()
        check("reload_gallery 无服务时不崩", True)
    except Exception as exc:
        check("reload_gallery 无服务时不崩", False, repr(exc))

    # stop_capture 空跑不崩
    try:
        page.stop_capture()
        check("stop_capture 空跑不崩", True)
    except Exception as exc:
        check("stop_capture 空跑不崩", False, repr(exc))

    # close_service 空跑不崩
    try:
        page.close_service()
        check("close_service 空跑不崩", True)
    except Exception as exc:
        check("close_service 空跑不崩", False, repr(exc))

    # _refresh / _hud_text 空跑
    page._last_info = {"fps": 12.3}
    page._refresh()
    check("FPS 标签更新", "12.3" in page.fps_label.text(), page.fps_label.text())
    check("_hud_text 未开始", page._hud_text(None) == "未开始", page._hud_text(None))


# ================================================================
# 工具
# ================================================================
def _unit(v):
    a = np.asarray(v, dtype=np.float32).reshape(-1).copy()
    n = float(np.linalg.norm(a))
    return a if n < 1e-12 else (a / n).astype(np.float32)


def _synth(w=640, h=480, pupil=11):
    img = np.full((h, w, 3), 190, np.uint8)
    cx, cy = w // 2, h // 2
    cv2.ellipse(img, (cx, cy), (110, 145), 0, 0, 360, (205, 215, 228), -1)
    for sx in (-1, 1):
        exx, eyy = cx + sx * 42, cy - 28
        cv2.ellipse(img, (exx, eyy), (20, 12), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(img, (exx, eyy), pupil, (45, 45, 45), -1)
        cv2.circle(img, (exx, eyy), int(pupil * 0.45), (10, 10, 10), -1)
    cv2.ellipse(img, (cx, cy + 22), (14, 24), 0, 0, 360, (170, 180, 195), -1)
    cv2.ellipse(img, (cx, cy + 72), (38, 14), 0, 0, 180, (110, 70, 80), 3)
    for k in range(3):
        cv2.line(img, (cx - 55, cy - 70 + k * 6), (cx + 55, cy - 70 + k * 6),
                 (150, 160, 175), 1)
    return img


def _write(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    buf.tofile(str(path))


def _pose_row(yaw, cx=320.0, cy=240.0, w=200.0, h=240.0, score=0.95):
    """构造一行 (15,) 人脸记录：bbox + 5 点（按 yaw 平移鼻尖）+ 置信度。

    ★ v2.4：真实 YuNet 在合成脸上 yaw 恒为 0（永远算正脸），
      要测"采到左/右脸"必须直接喂 faces 行。
    """
    lm = np.array([
        [cx - w * 0.15, cy - h * 0.05], [cx + w * 0.15, cy - h * 0.05],
        [cx + yaw * w, cy + h * 0.05],
        [cx - w * 0.12, cy + h * 0.12], [cx + w * 0.12, cy + h * 0.12],
    ], dtype=np.float32)
    return np.array([cx - w / 2, cy - h / 2, w, h, *lm.reshape(-1).tolist(), score],
                    dtype=np.float32)


# ================================================================
if __name__ == "__main__":
    print("=== M3/M4 界面逻辑自检（A3-19：不开摄像头）===")
    print(f"QT_QPA_PLATFORM={os.environ.get('QT_QPA_PLATFORM')}")
    app = QApplication(sys.argv)
    test_describe()
    test_page()
    test_recognize_describe()
    test_recognize_page()
    print(f"\n{'=' * 46}\n通过 {PASS} / 失败 {FAIL} / 合计 {PASS + FAIL}")
    sys.exit(1 if FAIL else 0)
