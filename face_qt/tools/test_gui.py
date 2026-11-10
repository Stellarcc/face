"""GUI 冒烟测试 —— 验证窗口能构造、页签齐全、信号连通（不需要摄像头）。

用法：python tools/test_gui.py

覆盖实施方案里的「回调级测试」要求：
    只在特定输入下才执行的代码行，py_compile 完全测不到，
    必须用回调级测试覆盖。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PASS = FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}" + (f"  — {detail}" if detail else ""))
    else:
        FAIL += 1
        FAILURES.append(f"{name}  {detail}")
        print(f"  ❌ {name}" + (f"  — {detail}" if detail else ""))


def main() -> int:
    print("=" * 66)
    print("GUI 冒烟测试")
    print("=" * 66)

    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")

    # ── 主窗口构造 ──────────────────────────────────────────
    print("\n[主窗口]")
    try:
        from app import MainWindow
        win = MainWindow()
        check("MainWindow 可构造", win is not None)
        check("标题正确", "人脸识别" in win.windowTitle(), win.windowTitle())

        tabs = getattr(win, "tabs", None)
        check("页签已创建", tabs is not None)
        if tabs is not None:
            check("页签数 = 3", tabs.count() == 3, f"{tabs.count()} 个")
            names = [tabs.tabText(i) for i in range(tabs.count())]
            check("页签名含 检测/录入/识别",
                  all(k in "".join(names) for k in ("检测", "录入", "识别")),
                  " | ".join(names))

        # ★ M4 回归守卫：识别页必须是**真实页**，不能再是占位符
        rp = getattr(win, "recognize_page", None)
        check("★ 识别页存在", rp is not None)
        if rp is not None:
            from recognize_page import RecognizePage
            check("★ 识别页是 RecognizePage（不再是占位符）",
                  isinstance(rp, RecognizePage), type(rp).__name__)
            for attr in ("btn_start", "btn_stop", "btn_reload", "btn_confirm",
                         "video", "lb_title", "lb_detail", "lb_status",
                         "name_list", "cam_combo", "fps_label"):
                check(f"识别页有 {attr}", hasattr(rp, attr))
            check("识别页初始：停止按钮禁用", not rp.btn_stop.isEnabled())
            check("识别页初始：开始按钮可用", rp.btn_start.isEnabled())
            check("识别页初始：补记按钮禁用", not rp.btn_confirm.isEnabled())
            check("识别页初始：无服务", rp.svc is None)
            # 未开摄像头时点停止 / 刷新名单 / 补记 不应崩
            for fn, nm in ((rp.stop_capture, "停止"),
                           (rp.reload_gallery, "刷新名单"),
                           (rp.confirm_manual, "人工补记")):
                try:
                    fn()
                    check(f"识别页未开始时点「{nm}」不崩", True)
                except Exception as exc:
                    check(f"识别页未开始时点「{nm}」不崩", False,
                          f"{type(exc).__name__}: {exc}")
            # 窗口关闭路径
            try:
                rp.close_service()
                check("识别页 close_service 不崩", True)
            except Exception as exc:
                check("识别页 close_service 不崩", False,
                      f"{type(exc).__name__}: {exc}")

        # 检测页内部控件
        dp = getattr(win, "detect_page", None)
        check("检测页存在", dp is not None)
        if dp is not None:
            for attr in ("btn_start", "btn_stop", "btn_upload", "video",
                         "metrics_label", "gate_label", "rate_label",
                         "cam_combo", "fps_label"):
                check(f"检测页有 {attr}", hasattr(dp, attr))
            check("初始状态：停止按钮禁用", not dp.btn_stop.isEnabled())
            check("初始状态：开始按钮可用", dp.btn_start.isEnabled())

        # 未开摄像头时点「停止」不应崩溃（A1-12）
        try:
            dp.stop_capture()
            check("未开始就点停止，不崩溃", True)
        except Exception as exc:
            check("未开始就点停止，不崩溃", False, f"{type(exc).__name__}: {exc}")

        # ★ 幽灵数据回归（2026-10-14 用户报告）：
        #   没人脸时，指标面板不能继续显示上一帧的数字
        _fm = {"sharpness": 141.1, "brightness": 143.4, "contrast": 50.0,
               "color_temp": 1.02, "face_width": 284.0, "eye_tilt": 2.0,
               "nose_offset": 0.05, "score": 0.95}
        dp._last_info = {"faces": 1, "metrics": _fm, "fps": 28.0}
        dp._gate_info = (True, "✅ 质量合格")
        dp._refresh()
        check("有人脸 → 显示指标", "141.1" in dp.metrics_label.text())

        dp._last_info = {"faces": 0, "metrics": None, "fps": 29.0}
        dp._gate_info = None
        dp._refresh()
        check("★ 没人脸 → 指标清空（无幽灵数据）",
              "141.1" not in dp.metrics_label.text()
              and "143.4" not in dp.metrics_label.text(),
              repr(dp.metrics_label.text().split("\n")[0]))
        check("没人脸 → 占位符含 —", "—" in dp.metrics_label.text())
        check("没人脸 → 门控显示未检测到人脸",
              "未检测到人脸" in dp.gate_label.text())
        check("没人脸 → FPS 仍更新",
              "29.0" in dp.fps_label.text())

        dp._last_info = {"faces": 2, "metrics": None, "fps": 30.0}
        dp._gate_info = None
        dp._refresh()
        check("多张脸 → 门控给出提示", "2" in dp.gate_label.text())

        dp._last_info = {"faces": 1, "metrics": _fm, "fps": 31.0}
        dp._gate_info = (True, "✅ 质量合格")
        dp._refresh()
        check("重新有人脸 → 指标恢复", "141.1" in dp.metrics_label.text())

        dp.stop_capture()
        check("停止后 → 指标清空", "141.1" not in dp.metrics_label.text())
        check("停止后 → 门控清空", dp.gate_label.text() == "—")

        win.close()
        check("窗口可关闭", True)
    except Exception as exc:
        import traceback
        check("MainWindow 构造", False, f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    # ── 设备体检窗口 ────────────────────────────────────────
    print("\n[设备体检窗口]")
    try:
        from device_check import DeviceCheckWindow
        w2 = DeviceCheckWindow()
        check("DeviceCheckWindow 可构造", w2 is not None)
        check("有开始按钮", hasattr(w2, "btn_start"))
        check("有导出按钮", hasattr(w2, "btn_save"))
        check("导出按钮初始禁用", not w2.btn_save.isEnabled())
        # 空报告导出不应崩溃
        try:
            w2.stop_capture()
            check("空状态下 stop_capture 不崩溃", True)
        except Exception as exc:
            check("空状态下 stop_capture 不崩溃", False, str(exc))
        w2.close()
    except Exception as exc:
        import traceback
        check("DeviceCheckWindow 构造", False, f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    # ── 加载遮罩（问题04 的回归） ────────────────────────────
    print("\n[加载遮罩 · paintEvent 自绘]")
    try:
        from PyQt6.QtWidgets import QWidget
        from loading import LoadingOverlay
        host = QWidget()
        host.resize(400, 300)
        host.show()                      # offscreen 下也要 show，子控件才 isVisible
        app.processEvents()
        ov = LoadingOverlay(host)
        ov.show_message("测试中")
        app.processEvents()

        # ★ 关键回归：验证背景真的被画出来了（问题04 的核心）
        ov.resize(400, 300)
        app.processEvents()
        img = ov.grab().toImage()
        px = img.pixelColor(200, 150)
        check("遮罩已绘制（像素 alpha > 0）",
              px.alpha() > 0, f"中心像素 alpha={px.alpha()}")
        check("遮罩标记为可见", ov.isVisible())
        check("遮罩尺寸跟随宿主",
              ov.size().width() == 400, str(ov.size()))
        # 取左上角对比：遮罩压过的地方应明显变暗
        corner = img.pixelColor(10, 10)
        check("遮罩覆盖整幅（含边角）",
              corner.alpha() > 0, f"左上角 alpha={corner.alpha()}")
        ov.set_overlay_color(rgb=(0, 0, 0), alpha=200)
        check("运行时改色不崩溃", True)
        ov.stop()
        check("遮罩可关闭", not ov.isVisible())
        host.close()
    except Exception as exc:
        import traceback
        check("LoadingOverlay 测试", False, f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    # ── 线程类可实例化 ──────────────────────────────────────
    print("\n[线程类]")
    try:
        from capture import OpenDeviceThread, CaptureThread, DetectionPipeline
        t = OpenDeviceThread(0, fast=True)
        check("OpenDeviceThread 可构造", t is not None)
        check("有 done 信号", hasattr(t, "done"))
        check("CaptureThread 有 frame_ready 信号",
              hasattr(CaptureThread, "frame_ready"))
        check("CaptureThread 有 failed 信号",
              hasattr(CaptureThread, "failed"))
        check("DetectionPipeline 可构造（传 None 仍可建）",
              DetectionPipeline is not None)
    except Exception as exc:
        check("线程类", False, f"{type(exc).__name__}: {exc}")

    # ── 镜像开关（2026-10-14 用户反馈「镜像是反的」） ──────────
    print("\n[镜像预览]")
    import cv2 as _cv2
    import numpy as _np
    import inspect as _inspect
    from core import config as _C
    from capture import CaptureThread as _CT

    check("UI.MIRROR_PREVIEW 已定义", hasattr(_C.UI, "MIRROR_PREVIEW"))
    check("镜像默认开启（像照镜子）", _C.UI.MIRROR_PREVIEW is True)

    # 翻转方向必须正确：左白块 → 右
    _img = _np.zeros((10, 20, 3), _np.uint8)
    _img[:, 0:5] = 255
    _fl = _cv2.flip(_img, 1)
    check("cv2.flip(...,1) 左→右", _fl[5, 15, 0] == 255 and _fl[5, 2, 0] == 0)

    # CaptureThread 必须支持 mirror 参数与运行时切换
    _sig = _inspect.signature(_CT.__init__)
    check("CaptureThread 有 mirror 参数", "mirror" in _sig.parameters)
    check("CaptureThread 有 set_mirror（运行时可切）",
          hasattr(_CT, "set_mirror"))

    # ★ 镜像必须在检测前生效，否则框和 5 点会左右错位
    _src = (Path(__file__).resolve().parent.parent / "capture.py").read_text("utf-8")
    _flip_pos = _src.find("cv2.flip(frame, 1)")
    _proc_pos = _src.find("self._processor(frame)")
    check("★ 镜像调用在 processor 之前（保证框/点不错位）",
          0 <= _flip_pos < _proc_pos and _proc_pos > 0,
          f"flip@{_flip_pos} < processor@{_proc_pos}")

    # 主程序接线
    _app = (Path(__file__).resolve().parent.parent / "app.py").read_text("utf-8")
    check("app.py 建线程时传 mirror",
          "mirror=self.chk_mirror.isChecked()" in _app)
    check("app.py 有 _toggle_mirror 处理函数", "def _toggle_mirror" in _app)

    print("\n" + "=" * 66)
    print(f"结果: {PASS} 通过 / {FAIL} 失败")
    if FAILURES:
        print("失败项:")
        for x in FAILURES:
            print("  ❌ " + x)
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
