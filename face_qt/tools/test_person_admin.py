"""学生信息管理服务自检（`service/person_admin_service.py`）。

为什么单独一个脚本：
    「学生基本信息」和「人脸采集」拆成两个模块后，
    这里要钉死三件与**权限/数据安全**直接相关的事：

    ① **停用 = 真的不被识别**（不是界面变灰而已）——
       `feature_repo.load_gallery` 只取 `face_status='active'`，
       停用的人进不了 gallery，Matcher 认不出。
    ② **导入名单不会误激活停用的人** —— 教务批量导入时只改姓名/院系，
       绝不能顺手把 `face_status` 改回 active（那会让"停用"在下次导入后失效，
       而且是在用户毫无预期的情况下恢复识别）。
    ③ **彻底删除 vs 停用** —— 前者级联删考勤（不可撤销），后者全保留。

★ 用临时库 + 临时照片目录，不碰用户的 face_data/。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core import config as C
from core.matcher import Matcher
from repository import attendance_repo as att_repo
from repository import db as rdb
from repository import feature_repo, person_repo, photo_repo
from service import person_admin_service as PA
from service import roster_service as RS

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


def unit(seed: int) -> np.ndarray:
    v = np.random.RandomState(seed).rand(C.Recognize.FEATURE_DIM).astype(np.float32)
    return v / float(np.linalg.norm(v))


def touch_photo(student_no: str, name: str) -> str:
    rel = f"{student_no}/{name}"
    p = Path(C.PHOTOS_DIR) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\xff\xd8\xff\xd9")
    return rel


print("=== 学生信息管理服务自检（person_admin_service）===")

TMP = Path(tempfile.mkdtemp(prefix="padmin_"))
C.PHOTOS_DIR = TMP / "photos"
C.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
conn = rdb.connect(TMP / "padmin.db")


# ================================================================ [1] 新增 / 读
print("\n[1] add_person / list_people / get_person")

pid_a = PA.add_person(conn, "A001", "甲同学", "计算机")
check("新增返回 person_id", pid_a > 0, str(pid_a))
check("默认 face_status = active",
      PA.get_person(conn, "A001").face_status == "active")
check("PersonRow.is_active", PA.get_person(conn, "A001").is_active is True)
check("get_person 不存在 → None", PA.get_person(conn, "没有这个人") is None)

row = PA.get_person(conn, "A001")
check("字段回填正确",
      row.name == "甲同学" and row.dept == "计算机", f"{row.name}/{row.dept}")
check("status_text = 启用", row.status_text == "启用", row.status_text)

try:
    PA.add_person(conn, "", "没学号")
    check("空学号应报错", False)
except ValueError:
    check("空学号 → ValueError", True)

try:
    PA.add_person(conn, "A001", "重复学号")
    check("重复学号应报错", False)
except Exception as exc:
    check("重复学号 → 抛异常（UNIQUE）", "UNIQUE" in str(exc).upper()
          or "unique" in str(exc).lower(), type(exc).__name__)

PA.add_person(conn, "B002", "乙同学", "软件")
check("列表含 2 人", len(PA.list_people(conn)) == 2, str(len(PA.list_people(conn))))


# ================================================================ [2] 修改
print("\n[2] update_person（只改姓名/院系）")

n = PA.update_person(conn, "A001", name="甲改", dept="数学")
check("受影响行数 = 1", n == 1, str(n))
row = PA.get_person(conn, "A001")
check("姓名已改", row.name == "甲改", row.name)
check("院系已改", row.dept == "数学", row.dept)
check("不传 name 时不改", PA.update_person(conn, "A001", dept="物理") == 1
      and PA.get_person(conn, "A001").name == "甲改")
check("改不存在的学号 → 0", PA.update_person(conn, "ZZZ", name="x") == 0)


# ================================================================ [3] 停用 / 启用
print("\n[3] disable / enable（软删除）")

# 给甲造 5 张样本 + 1 条考勤
for i in range(3):
    feature_repo.insert_feature(conn, pid_a, unit(i), pose="front")
feature_repo.insert_feature(conn, pid_a, unit(10), pose="left")
feature_repo.insert_feature(conn, pid_a, unit(11), pose="right")
att_repo.mark(conn, pid_a, "2026-10-20-AM")

n_gal_before = feature_repo.load_gallery(conn)[0].shape[0]
check("停用前 gallery 含甲的 5 行", n_gal_before == 5, str(n_gal_before))

check("★ disable_person 返回 1", PA.disable_person(conn, "A001") == 1)
row = PA.get_person(conn, "A001")
check("★ face_status = disabled", row.face_status == "disabled", row.face_status)
check("★ is_active = False", row.is_active is False)
check("★ status_text = 已停用", row.status_text == "已停用", row.status_text)

# ── 核心：停用后必须真的进不了 gallery ──
feats, meta = feature_repo.load_gallery(conn)
check("★★ 停用后 gallery 不含此人（0 行）", feats.shape[0] == 0, str(feats.shape))

m = Matcher.from_conn(conn)
check("★★ Matcher 空库", m.empty is True)
r = m.match(unit(0))
check("★★ 停用的人认不出来（EMPTY）", r.code == "EMPTY", f"{r.code} {r.message}")

# 样本与考勤必须原样保留
check("★ 人脸样本仍保留（5 张）", feature_repo.count(conn, pid_a) == 5,
      str(feature_repo.count(conn, pid_a)))
check("★ 考勤仍保留（1 条）", att_repo.count_by_person(conn, pid_a) == 1)

# roster 读模型要能反映
rr = RS.get_row(conn, "A001")
check("★ RosterRow.face_status = disabled", rr.face_status == "disabled")
check("★ RosterRow.can_capture = False", rr.can_capture is False)
check("★ 名单里状态显示「已停用」", rr.status_text == "已停用", rr.status_text)

# ── 启用恢复 ──
check("enable_person 返回 1", PA.enable_person(conn, "A001") == 1)
check("恢复 active", PA.get_person(conn, "A001").is_active is True)
feats2, _ = feature_repo.load_gallery(conn)
check("★ 启用后 gallery 恢复 5 行", feats2.shape[0] == 5, str(feats2.shape))
check("★ 启用后能认出本人", Matcher.from_conn(conn).match(unit(0)).matched is True)

# 非法状态
try:
    PA.set_status(conn, "A001", "deleted")
    check("非法 status 应报错", False)
except ValueError:
    check("非法 status → ValueError", True)

check("停用不存在的人 → 0", PA.disable_person(conn, "ZZZ") == 0)


# ================================================================ [4] 彻底删除
print("\n[4] delete_forever（级联 + 照片备份）")

PA.add_person(conn, "C003", "丙同学", "")
pid_c = PA.get_person(conn, "C003").person_id
for i in range(2):
    feature_repo.insert_feature(conn, pid_c, unit(30 + i), pose="front")
att_repo.mark(conn, pid_c, "2026-10-20-AM")
att_repo.mark(conn, pid_c, "2026-10-20-PM")
rel = touch_photo("C003", "c_raw.jpg")
photo_repo.insert_photo(conn, pid_c, rel, None)
abs_c = Path(C.PHOTOS_DIR) / rel
check("删除前：2 样本 / 2 考勤 / 照片在", feature_repo.count(conn, pid_c) == 2
      and att_repo.count_by_person(conn, pid_c) == 2 and abs_c.exists())

rep = PA.delete_forever(conn, "C003")
check("返回报告", rep is not None and rep.student_no == "C003")
check("报告样本数 = 2", rep.n_samples == 2, str(rep.n_samples))
check("报告考勤数 = 2", rep.n_attendance == 2, str(rep.n_attendance))
check("★ 档案已删", not person_repo.exists(conn, "C003"))
check("★ 特征级联删净", feature_repo.count(conn, pid_c) == 0)
check("★ 考勤级联删净（与停用的关键区别）",
      att_repo.count_by_person(conn, pid_c) == 0)
check("★ 照片已移到备份", not abs_c.exists()
      and rep.backup_dir is not None
      and (Path(rep.backup_dir) / "c_raw.jpg").exists(), str(rep.backup_dir))
check("删不存在的人 → None", PA.delete_forever(conn, "没有这个人") is None)


# ================================================================ [5] CSV 解析
print("\n[5] parse_roster_csv（纯解析，不碰库）")

csv1 = TMP / "plain.csv"
csv1.write_text("D001,丁同学,外语\nD002,戊同学\n", encoding="utf-8")
rows, hdr = PA.parse_roster_csv(csv1)
check("读到 2 行", len(rows) == 2, str(rows))
check("无表头时 header_skipped = False", hdr is False)
check("院系可空", rows[1][3] == "", repr(rows[1][3]))
check("行号从 1 开始", rows[0][0] == 1, str(rows[0][0]))

csv2 = TMP / "header.csv"
csv2.write_text("学号,姓名,院系\nF001,己同学,法学\n", encoding="utf-8-sig")
rows, hdr = PA.parse_roster_csv(csv2)
check("★ 识别并跳过表头", hdr is True and len(rows) == 1, f"{hdr} {rows}")
check("★ UTF-8 BOM 能读（Excel 导出常见）", rows[0][1] == "F001", rows[0][1])

csv3 = TMP / "gbk.csv"
csv3.write_bytes("G001,庚同学,医学\n".encode("gbk"))
rows, _ = PA.parse_roster_csv(csv3)
check("★ GBK 编码能读", len(rows) == 1 and rows[0][3] == "医学", str(rows))

csv4 = TMP / "blank.csv"
csv4.write_text("\n\nH001,辛同学\n\n", encoding="utf-8")
rows, _ = PA.parse_roster_csv(csv4)
check("★ 空行自动跳过", len(rows) == 1, str(len(rows)))

csv5 = TMP / "quoted.csv"
csv5.write_text('"I001","壬,同学","信息,学院"\n', encoding="utf-8")
rows, _ = PA.parse_roster_csv(csv5)
check("★ 引号内的逗号不被切开", len(rows) == 1 and rows[0][3] == "信息,学院",
      str(rows))


# ================================================================ [5.5] Excel
print("\n[5.5] Excel 直接导入（不要求用户另存为 CSV）")
try:
    from openpyxl import Workbook
    _HAS_XLSX = True
except ImportError:
    _HAS_XLSX = False
    print("  SKIP  未安装 openpyxl（pip install openpyxl）")

if _HAS_XLSX:
    xlsx = TMP / "roster.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.append(["计算机学院 2023 级名单"])        # 标题行：只有 1 列有值
    ws.append([])                                # 空行
    ws.append(["学号", "姓名", "院系"])           # 表头
    ws.append([202311608, "赵晓敏", "计算机"])    # ★ 学号是**数字**（Excel 常见）
    ws.append(["20241216", "罗志祥", None])       # 院系空
    ws.append([None, None, None])                 # 全空行
    wb.save(xlsx)

    rows, hdr = PA.parse_roster_file(xlsx)
    check("★ Excel(.xlsx) 能直接读", len(rows) == 2, str(rows))
    check("★ 自动跳过单列标题行（不误判成学号）",
          rows[0][1] == "202311608", str(rows[0]))
    check("★ 跳过表头", hdr is True, str(hdr))
    check("★★ 数字学号不会变成 202311608.0",
          rows[0][1] == "202311608", rows[0][1])
    check("姓名正确", rows[0][2] == "赵晓敏", rows[0][2])
    check("空院系 → 空串", rows[1][3] == "", repr(rows[1][3]))

    pre_x = PA.import_roster(conn, xlsx, dry_run=True)
    check("★ xlsx dry_run 报 2 条新增", pre_x.added == 2, pre_x.summary())
    rep_x = PA.import_roster(conn, xlsx)
    check("★ xlsx 真导入成功", rep_x.added == 2, rep_x.summary())
    check("★ 库里出现这条学生",
          PA.get_person(conn, "202311608") is not None)
    check("★ 姓名/院系落库正确",
          PA.get_person(conn, "202311608").name == "赵晓敏"
          and PA.get_person(conn, "202311608").dept == "计算机")

    # 旧版 .xls：openpyxl 读不了。但 .xls 实际有三种"真身"，全都要认。
    # ── ① 真·Excel 97-2003 二进制（用 xlwt 造，仅测试用）──
    try:
        import xlwt
        _HAS_XLWT = True
    except ImportError:
        _HAS_XLWT = False
        print("  SKIP  未安装 xlwt（不测真二进制 .xls）")

    if _HAS_XLWT:
        real_xls = TMP / "real.xls"
        wb2 = xlwt.Workbook()
        sh = wb2.add_sheet("名单")
        for col, v in enumerate(("学号", "姓名", "院系")):
            sh.write(0, col, v)
        sh.write(1, 0, 202311701)          # ★ 数字学号
        sh.write(1, 1, "二进制甲")
        sh.write(1, 2, "计算机")
        sh.write(2, 0, "202311702")
        sh.write(2, 1, "二进制乙")
        wb2.save(str(real_xls))

        rows_r, _ = PA.parse_roster_file(real_xls)
        check("★ 真·二进制 .xls 能读", len(rows_r) == 2, str(rows_r))
        check("★★ 真 xls 的数字学号不带 .0",
              rows_r[0][1] == "202311701", rows_r[0][1])
        check("真 xls 姓名/院系正确",
              rows_r[0][2] == "二进制甲" and rows_r[0][3] == "计算机",
              str(rows_r[0]))

        # 真 xls 也要能真的导进库
        rep_rx = PA.import_roster(conn, real_xls)
        check("★ .xls 能真导入", rep_rx.added == 2, rep_rx.summary())

    # ── ② HTML 表格伪装成 .xls（教务系统"导出 Excel"最常见的就是这个）──
    html_xls = TMP / "html.xls"
    html_xls.write_text(
        "<html><body><table>"
        "<tr><td>计算机学院 2023 级名单</td></tr>"
        "<tr><td>学号</td><td>姓名</td><td>院系</td></tr>"
        "<tr><td>202311801</td><td>网页甲</td><td>计算机</td></tr>"
        "<tr><td>202311802</td><td>网页乙</td><td></td></tr>"
        "</table></body></html>", encoding="utf-8")
    rows_h, _ = PA.parse_roster_file(html_xls)
    check("★★ HTML 伪装的 .xls 也能读", len(rows_h) == 2, str(rows_h))
    check("HTML 版内容正确（标题行已跳过）",
          rows_h[0][1] == "202311801" and rows_h[0][2] == "网页甲",
          str(rows_h[0]))

    # ── ③ XML Spreadsheet 2003（另一种 .xls 伪装）──
    #   注意：真实文件一定声明了 xmlns:ss（否则 `ss:Type` 是"未绑定前缀"），
    #   第一版样例漏了它，ET 直接报 ParseError。
    xml_xls = TMP / "xml.xls"
    xml_xls.write_text(
        '<?xml version="1.0"?>'
        '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"'
        ' xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">'
        '<Worksheet><Table>'
        '<Row><Cell><Data ss:Type="String">学号</Data></Cell>'
        '<Cell><Data ss:Type="String">姓名</Data></Cell></Row>'
        '<Row><Cell><Data ss:Type="String">202311901</Data></Cell>'
        '<Cell><Data ss:Type="String">XML甲</Data></Cell></Row>'
        '</Table></Worksheet></Workbook>', encoding="utf-8")
    rows_x, _ = PA.parse_roster_file(xml_xls)
    check("★ XML Spreadsheet 的 .xls 也能读", len(rows_x) == 1, str(rows_x))
    check("XML 版内容正确", rows_x[0][2] == "XML甲", str(rows_x))

    # ── ④ 三种都不是 → 必须给出可执行提示 ──
    fake_xls = TMP / "old.xls"
    fake_xls.write_bytes(b"\xd0\xcf\x11\xe0fake")
    try:
        PA.parse_roster_file(fake_xls)
        check(".xls 垃圾内容应该报错", False)
    except ValueError as exc:
        check("★ 无法识别 → 提示另存为 xlsx", "xlsx" in str(exc), str(exc))

    # 未知扩展名按文本 CSV 处理（.txt 很常见）
    txt = TMP / "list.txt"
    txt.write_text("T001,文本同学,外语\n", encoding="utf-8")
    rows_t, _ = PA.parse_roster_file(txt)
    check("★ .txt 按 CSV 处理",
          len(rows_t) == 1 and rows_t[0][1] == "T001", str(rows_t))


# ================================================================ [6] 导入
print("\n[6] import_roster（dry_run / skip / update / 错误行）")

n_before = len(PA.list_people(conn))
pre = PA.import_csv(conn, csv1, dry_run=True)
check("dry_run 报告 2 条新增", pre.added == 2 and pre.changed == 2, pre.summary())
check("★ dry_run 真的不写库",
      len(PA.list_people(conn)) == n_before, str(len(PA.list_people(conn))))
check("dry_run 报告标记 dry_run", pre.dry_run is True)
check("summary 文案含「预览」", "预览" in pre.summary(), pre.summary())

rep = PA.import_csv(conn, csv1)
check("真导入 added = 2", rep.added == 2, rep.summary())
check("库里有 D001 / D002",
      PA.get_person(conn, "D001") is not None
      and PA.get_person(conn, "D002") is not None)

# 幂等：再导一次全 skip
rep2 = PA.import_csv(conn, csv1)
check("★ 重复导入全部跳过（幂等）", rep2.skipped == 2 and rep2.added == 0,
      rep2.summary())
check("没有产生重复档案", len(PA.list_people(conn)) == n_before + 2)

# ── 重点：update 模式不能把停用的人激活 ──
PA.disable_person(conn, "D001")
check("准备：D001 已停用",
      PA.get_person(conn, "D001").face_status == "disabled")

csv_up = TMP / "upd.csv"
csv_up.write_text("D001,丁改名,新学院\nD002,戊同学,软件\n", encoding="utf-8")
rep3 = PA.import_csv(conn, csv_up, mode=PA.MODE_UPDATE)
check("update 模式 updated = 2", rep3.updated == 2, rep3.summary())
check("★ 姓名/院系已更新",
      PA.get_person(conn, "D001").name == "丁改名"
      and PA.get_person(conn, "D001").dept == "新学院")
check("★★ 导入不会把停用的人激活（仍 disabled）",
      PA.get_person(conn, "D001").face_status == "disabled",
      PA.get_person(conn, "D001").face_status)

# ── 错误行 ──
csv_bad = TMP / "bad.csv"
csv_bad.write_text("J001,正确同学\n,没学号\nK001,\n", encoding="utf-8")
rep4 = PA.import_csv(conn, csv_bad, dry_run=True)
check("1 条新增 + 2 条错误", rep4.added == 1 and rep4.errors == 2, rep4.summary())
errs = rep4.error_rows()
check("错误行指出「学号为空」", any("学号" in e.message for e in errs),
      str([e.message for e in errs]))
check("错误行指出「姓名为空」", any("姓名" in e.message for e in errs),
      str([e.message for e in errs]))
check("★ 错误行带源文件行号", all(e.line > 0 for e in errs),
      str([e.line for e in errs]))

# 非法 mode
try:
    PA.import_csv(conn, csv1, mode="replace")
    check("非法 mode 应报错", False)
except ValueError:
    check("非法 mode → ValueError", True)

# 不存在的文件
try:
    PA.import_csv(conn, TMP / "nope.csv")
    check("文件不存在应报错", False)
except FileNotFoundError:
    check("文件不存在 → FileNotFoundError", True)


# ================================================================ [7] 边界
print("\n[7] 边界")

empty_db = rdb.connect(TMP / "empty.db")
check("空库 list_people → []", PA.list_people(empty_db) == [])
check("空库 get_person → None", PA.get_person(empty_db, "X") is None)
check("空库 import 只读文件不崩",
      PA.import_csv(empty_db, csv1, dry_run=True).added == 2)

# include_disabled=False 只列活跃
PA.disable_person(conn, "D002")
active_only = PA.list_people(conn, include_disabled=False)
check("★ include_disabled=False 排除停用的人",
      all(p.is_active for p in active_only)
      and len(active_only) < len(PA.list_people(conn)),
      f"{len(active_only)} vs {len(PA.list_people(conn))}")

conn.close()
empty_db.close()

print(f"\n通过 {PASS} / 失败 {FAIL}  合计 {PASS + FAIL}")
sys.exit(1 if FAIL else 0)
