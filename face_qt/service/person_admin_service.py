"""service.person_admin_service —— 学生基本信息（person 表）的管理。

★★ 为什么与 roster_service 分开（2026-10-20）★★
    「学生基本信息」和「人脸采集」是**两个职责、通常也是两个人**：

        教务 / 辅导员  →  维护 学号 / 姓名 / 院系（本模块）
                          在办公室，一学期批量一次，几百条
        采集员        →  采人脸样本（roster_service + enroll_service）
                          在摄像头前，现场逐个，一次 5 张

    分开的三个实际好处：
      ① **权限边界清楚**：能改名单 ≠ 能删人脸/考勤
         （尤其是「彻底删除」会级联删考勤，不该和"改个姓名"是同一个权限）
      ② **批量入口自然**：教务给的一定是 Excel/CSV → 本模块提供 `import_csv`
      ③ **将来接 Web 只换这里**：采集端（有摄像头那台机器）一行不用改

★★ 停用 vs 彻底删除 —— 本模块最重要的语义 ★★

    停用（face_status='disabled'）
        · 不参与识别 —— `feature_repo.load_gallery` 的 SQL 只取
          `face_status='active'`，所以停用的人**进不了 gallery**，认不出来；
        · 人脸样本、照片、**考勤记录全部保留**；
        · 随时可恢复（`enable_person`）。

    彻底删除（`delete_forever`）
        · 连人脸样本 + 照片 + **考勤记录**一起删（靠 `ON DELETE CASCADE`）；
        · 不可撤销（照片会先移到 `_deleted/` 备份）。

    → **日常场景（转学、休学、毕业、换人）应该用「停用」**。
      只有"这条数据本来就不该存在"（录错的测试数据、重复建档）才用彻底删除。

    这条区分来自一个真实的权限风险：如果"删学生"顺手把考勤也删了，
    那么有名单维护权的人就**间接拥有删除考勤历史的权力** —— 那是审计事故。
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from repository import db as rdb
from repository import person_repo

from .photo_backup import backup_person_photos

# ---------------------------------------------------------------- 常量
STATUS_ACTIVE = "active"
STATUS_DISABLED = "disabled"
VALID_STATUS = (STATUS_ACTIVE, STATUS_DISABLED)


# ================================================================
# 读模型
# ================================================================
@dataclass(frozen=True)
class PersonRow:
    """一位学生的基本信息（不含人脸样本数量 —— 那是 roster_service 的视角）。"""

    person_id: int
    student_no: str
    name: str
    dept: str = ""
    face_status: str = STATUS_ACTIVE

    @property
    def is_active(self) -> bool:
        return self.face_status != STATUS_DISABLED

    @property
    def status_text(self) -> str:
        return "启用" if self.is_active else "已停用"


def _to_row(r) -> PersonRow:
    keys = r.keys()
    return PersonRow(
        person_id=int(r["id"]),
        student_no=r["student_no"] or "",
        name=r["name"] or "",
        dept=(r["dept"] or "") if "dept" in keys else "",
        face_status=(r["face_status"] or STATUS_ACTIVE) if "face_status" in keys
        else STATUS_ACTIVE,
    )


def list_people(conn: sqlite3.Connection, *,
                include_disabled: bool = True) -> list[PersonRow]:
    """列出学生（默认含已停用的，界面要能看见并恢复它们）。"""
    rows = person_repo.list_all(conn, only_active=not include_disabled)
    return [_to_row(r) for r in rows]


def get_person(conn: sqlite3.Connection, student_no: str) -> PersonRow | None:
    r = person_repo.get_by_student_no(conn, (student_no or "").strip())
    return None if r is None else _to_row(r)


# ================================================================
# 写：新增 / 修改
# ================================================================
def add_person(conn: sqlite3.Connection, student_no: str, name: str,
               dept: str = "") -> int:
    """新增一名学生（只建档，不采集人脸）。返回 person_id。

    Raises:
        ValueError: 学号/姓名为空。
        sqlite3.IntegrityError: 学号已存在（UNIQUE）—— 调用方负责提示。
    """
    return person_repo.create_person(conn, student_no, name, dept)


def update_person(conn: sqlite3.Connection, student_no: str, *,
                  name: str | None = None, dept: str | None = None) -> int:
    """改姓名/院系（None = 不改）。

    ★ 刻意**不动 face_status**（不提供参数）：
      教务导入名单时不该顺手把停用的人激活 —— 那会让"停用"在下次导入后失效，
      而且是在用户完全没预期的情况下恢复识别。启用必须显式调 `enable_person`。
    """
    return person_repo.update_info(conn, student_no, name=name, dept=dept)


# ================================================================
# 写：启用 / 停用（软删除）
# ================================================================
def set_status(conn: sqlite3.Connection, student_no: str, status: str) -> int:
    """设置启用状态。返回受影响行数（0 = 学号不存在）。

    Raises:
        ValueError: status 不是 active / disabled。
    """
    if status not in VALID_STATUS:
        raise ValueError(f"face_status 只能是 {VALID_STATUS}，实际 {status!r}")
    return person_repo.set_face_status(conn, (student_no or "").strip(), status)


def disable_person(conn: sqlite3.Connection, student_no: str) -> int:
    """停用：不参与识别，保留样本与考勤。返回受影响行数。"""
    return set_status(conn, student_no, STATUS_DISABLED)


def enable_person(conn: sqlite3.Connection, student_no: str) -> int:
    """恢复：重新参与识别（前提是他还有人脸样本）。"""
    return set_status(conn, student_no, STATUS_ACTIVE)


# ================================================================
# 写：彻底删除（高权限、不可撤销）
# ================================================================
@dataclass
class DeleteReport:
    """彻底删除的结果（界面日志/确认文案用）。"""

    student_no: str
    name: str
    n_samples: int = 0
    n_attendance: int = 0
    backup_dir: Path | None = None


def delete_forever(conn: sqlite3.Connection, student_no: str, *,
                   backup_tag: str = "ui_delete") -> DeleteReport | None:
    """**彻底删除**一名学生：档案 + 人脸样本 + 照片 + **考勤记录**。

    ★ 这是不可撤销的高危操作。日常场景请用 `disable_person`。

    级联靠 `PRAGMA foreign_keys=ON`（`rdb.connect` 已设）：
    person 一删，face_feature / face_photo / attendance 跟着删。
    照片在删行**之前**先移到 `_deleted/`，所以还有找回的可能。
    """
    from repository import attendance_repo, feature_repo  # 局部导入，避免顶层耦合

    row = get_person(conn, student_no)
    if row is None:
        return None
    n_samples = feature_repo.count(conn, row.person_id)
    n_att = attendance_repo.count_by_person(conn, row.person_id)

    bak = backup_person_photos(conn, row.person_id, row.student_no, backup_tag)
    with rdb.transaction(conn):
        person_repo.delete_person(conn, row.student_no, commit=False)
    return DeleteReport(
        student_no=row.student_no, name=row.name,
        n_samples=n_samples, n_attendance=n_att, backup_dir=bak,
    )


# ================================================================
# CSV 批量导入（教务给名单 → 采集端一次导完）
# ================================================================
# 表头识别：只要首行出现这些词，就认为是表头而不是数据
_HEADER_HINTS = ("学号", "姓名", "院系", "班级", "student_no", "name", "dept")

MODE_SKIP = "skip"        # 学号已存在 → 跳过（默认，最安全）
MODE_UPDATE = "update"    # 学号已存在 → 更新姓名/院系（不动人脸、不动状态）


@dataclass
class ImportRowResult:
    """导入结果里的一行。"""

    line: int                 # 源文件行号（从 1 开始，含表头）
    student_no: str = ""
    name: str = ""
    dept: str = ""
    action: str = "skip"      # add / update / skip / error
    message: str = ""


@dataclass
class ImportReport:
    """一次导入的汇总。"""

    path: str = ""
    dry_run: bool = False
    mode: str = MODE_SKIP
    total: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0
    errors: int = 0
    rows: list[ImportRowResult] = field(default_factory=list)
    header_skipped: bool = False

    @property
    def changed(self) -> int:
        return self.added + self.updated

    def summary(self) -> str:
        head = "预览（未写入）" if self.dry_run else "导入完成"
        return (f"{head}：共 {self.total} 行 —— 新增 {self.added}"
                f" · 更新 {self.updated} · 跳过 {self.skipped}"
                f" · 错误 {self.errors}")

    def error_rows(self) -> list[ImportRowResult]:
        return [r for r in self.rows if r.action == "error"]


def read_text_any(path) -> str:
    """按常见中文环境编码依次尝试解码（Excel 导出的 CSV 常见 BOM 或 GBK）。"""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文件编码（试过 utf-8 / gbk / gb18030）")


def _cell_to_str(v) -> str:
    """Excel 单元格 → 字符串。

    ★ 处理两个 Excel 特有的坑：
      ① 学号存成**数字**时 openpyxl 返回 int / float，
         直接 str() 会得到 `202311608.0`（多一个 .0）→ 学号对不上库里的人。
      ② 日期/公式（data_only=True 时公式给的是缓存值）统一转字符串即可。
    """
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else str(v)
    if isinstance(v, int):
        return str(v)
    return str(v).strip()


def _rows_from_matrix(matrix, *,
                      skip_title_rows: bool = True
                      ) -> tuple[list[tuple[int, str, str, str]], bool]:
    """把"二维表"统一成 (行号, 学号, 姓名, 院系)。

    CSV 和 Excel 都走这里，保证两种格式的语义完全一致
    （空行跳过 / 表头识别 / 标题行容忍）。

    Args:
        matrix: 可迭代的行，每行是可迭代的原始单元格值。
        skip_title_rows: 开头若出现"只有一列有值"的行（例如合并标题
            「计算机学院 2023 级名单」），跳过它 —— 教务的 Excel 几乎都有这行。
            只在还没读到任何数据行时生效。
    """
    out: list[tuple[int, str, str, str]] = []
    header_skipped = False
    for lineno, raw in enumerate(matrix, start=1):
        cells = [_cell_to_str(c) for c in raw]
        if not any(cells):
            continue
        non_empty = [c for c in cells if c]
        if skip_title_rows and not out and not header_skipped and len(non_empty) < 2:
            continue
        if not out and not header_skipped and _looks_like_header(cells):
            header_skipped = True
            continue
        no = cells[0] if len(cells) > 0 else ""
        name = cells[1] if len(cells) > 1 else ""
        dept = cells[2] if len(cells) > 2 else ""
        out.append((lineno, no, name, dept))
    return out, header_skipped


def parse_roster_csv(path) -> tuple[list[tuple[int, str, str, str]], bool]:
    """纯解析 CSV，不碰数据库。

    Returns:
        (rows, header_skipped)
        rows = [(行号, 学号, 姓名, 院系), ...]，已去掉空行。

    支持的格式：`学号,姓名[,院系]`，可有表头，可有引号。空行自动跳过。
    """
    text = read_text_any(path)
    return _rows_from_matrix(csv.reader(text.splitlines()))


# Excel 支持的扩展名。
#   .xlsx/.xlsm → openpyxl
#   .xls        → 见 parse_roster_xls（三种不同的东西都要认）
EXCEL_EXTS = (".xlsx", ".xlsm")
LEGACY_EXCEL_EXTS = (".xls",)


class _HtmlTableRows(HTMLParser):
    """从 HTML 里抠出 <tr>/<td> 的文本。

    ★ 为什么需要它：**很多教务系统"导出 Excel"导出的其实是 HTML 表格**
      （扩展名是 .xls，内容却是 `<html><table>`，用记事本打开就能看见）。
      xlrd 读这种文件会报 "Unsupported format, or corrupt file"，
      用户只会得到"你的软件读不了我的文件"这个结论。
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):  # noqa: D102
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):  # noqa: D102
        if tag in ("td", "th") and self._cell is not None:
            if self._row is not None:
                self._row.append(
                    "".join(self._cell).replace("\xa0", " ").strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):  # noqa: D102
        if self._cell is not None:
            self._cell.append(data)


def _xml_spreadsheet_rows(path) -> list[list[str]]:
    """XML Spreadsheet 2003（`.xls` 的另一种常见"伪装箱"）。"""
    import xml.etree.ElementTree as ET

    root = ET.parse(str(path)).getroot()
    rows: list[list[str]] = []
    for row in root.iter():
        if not row.tag.endswith("Row"):
            continue
        cells: list[str] = []
        for cell in row:
            if not cell.tag.endswith("Cell"):
                continue
            text = ""
            for data in cell:
                if data.tag.endswith("Data"):
                    text = data.text or ""
                    break
            cells.append(text)
        rows.append(cells)
    return rows


def parse_roster_xls(path) -> tuple[list[tuple[int, str, str, str]], bool]:
    """读旧版 `.xls`。

    ★ 现实中叫 `.xls` 的至少有**三种完全不同的东西**，都得认：

    | # | 实质 | 谁来读 |
    |---|---|---|
    | ① | 真·Excel 97-2003 二进制 | `xlrd` |
    | ② | **HTML 表格**（教务系统导出最常见） | 内置 `html.parser` |
    | ③ | XML Spreadsheet 2003 | `ElementTree` |

    先试 ①（最标准）；失败后按**文件头内容**判断 ②/③。
    三种都不是，才给出「请另存为 .xlsx」的提示 —— 而且说清判断依据。
    """
    try:
        import xlrd
    except ImportError:      # pragma: no cover - 装好就不会走到
        xlrd = None

    if xlrd is not None:
        try:
            book = xlrd.open_workbook(str(path), on_demand=True)
            try:
                sh = book.sheet_by_index(0)
                matrix = [sh.row_values(r) for r in range(sh.nrows)]
            finally:
                book.release_resources()
            return _rows_from_matrix(matrix)
        except Exception:
            # 不是标准二进制 xls → 落到下面判断伪装格式
            pass

    head = Path(path).read_bytes()[:8192].lower()

    # ★ 判断顺序很重要，不能反过来：
    #   XML Spreadsheet 的结构里也有 `<Table>`（大写 T，lower 后就是 `<table`），
    #   如果先判 HTML，就会把 XML 表格交给 html.parser —— 它找不到 <tr>/<td>，
    #   于是返回空行列表。**这是静默失败**：不报错，只是"没有数据"。
    #   所以先认 XML 的特征根节点 `<Workbook>`。
    if b"<workbook" in head or b"spreadsheet" in head:
        try:
            return _rows_from_matrix(_xml_spreadsheet_rows(path))
        except Exception as exc:
            raise ValueError(f"这个 XML 表格解析失败：{exc}") from exc

    if b"<table" in head or b"<html" in head or b"<tr" in head:
        parser = _HtmlTableRows()
        parser.feed(read_text_any(path))
        return _rows_from_matrix(parser.rows)

    # 三种都不是 —— 给出可执行的提示，**并且把文件头打出来**。
    # 这一步是为了排障：用户说"我的 xls 打不开"时，光说"格式不对"没用，
    # 必须让他（或我）看到这个文件到底长什么样。
    raw = Path(path).read_bytes()[:160]
    snippet = raw.decode("utf-8", "replace")
    snippet = "".join(ch if (ch.isprintable() or ch == " ") else "·"
                      for ch in snippet)[:80]
    raise ValueError(
        "这个 .xls 读不了 —— 它既不是标准 Excel 97-2003，也不是网页/XML 表格。\n\n"
        f"文件开头是：{snippet}\n"
        "（若以 PK 开头，其实是个 .xlsx 被改了扩展名；"
        "若全是乱码，文件可能损坏或加了密码）\n\n"
        "请用 Excel 打开后「另存为」→ 选「Excel 工作簿 (*.xlsx)」，再导入。")


def parse_roster_xlsx(path) -> tuple[list[tuple[int, str, str, str]], bool]:
    """解析 Excel（.xlsx / .xlsm）的第一个工作表。

    ★ 为什么用 `read_only=True` + `data_only=True`：
        read_only 是流式读（几百行的表也是毫秒级，不吃内存）；
        data_only 让公式单元格返回**缓存的计算结果**，而不是 "=A2&B2" 这种源码。

    ★ 已知限制（不是 bug，是 Excel 本身的）：
        学号如果那一列被设成「数字」格式，前导零会丢（00123 → 123）。
        导出/整理名单时把学号列设为「文本」即可。
    """
    try:
        from openpyxl import load_workbook
    except ImportError as exc:      # pragma: no cover - 装好就不会走到
        raise RuntimeError(
            "读取 Excel 需要 openpyxl，请在 face_qt 目录执行：\n"
            "  .venv\\Scripts\\pip install openpyxl"
        ) from exc

    wb = load_workbook(str(path), read_only=True, data_only=True)
    try:
        ws = wb.active if wb.active is not None else wb[wb.sheetnames[0]]
        return _rows_from_matrix(ws.iter_rows(values_only=True))
    finally:
        wb.close()


def parse_roster_file(path) -> tuple[list[tuple[int, str, str, str]], bool]:
    """按扩展名分派：CSV / Excel（.xlsx / .xls）都走这里。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 文件内容与扩展名不匹配且无法解析。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在：{p}")
    ext = p.suffix.lower()
    if ext in EXCEL_EXTS:
        return parse_roster_xlsx(p)
    if ext in LEGACY_EXCEL_EXTS:
        return parse_roster_xls(p)
    return parse_roster_csv(p)


def _looks_like_header(cells: list[str]) -> bool:
    joined = ",".join(c.lower() for c in cells)
    return any(h.lower() in joined for h in _HEADER_HINTS)


def import_roster(conn: sqlite3.Connection, path, *,
                  mode: str = MODE_SKIP,
                  dry_run: bool = False) -> ImportReport:
    """把名单文件（**CSV 或 Excel**）导入 person 表。

    Args:
        mode:    `skip` 已存在则跳过；`update` 已存在则更新姓名/院系。
        dry_run: True → 只判断会发生什么，**不写库**（CLI 默认先用它预览）。

    Returns:
        ImportReport（逐行结果 + 汇总）。

    ★ 逐行提交而不是整批一个事务：一行格式错误不该让前面 200 行白导。
      代价是导入中途崩溃会留下"导了一半"的状态 —— 但每行都是独立的
      「新建或更新一个人」，重跑一次导入是幂等的（skip 模式会跳过已存在的）。
    """
    if mode not in (MODE_SKIP, MODE_UPDATE):
        raise ValueError(f"mode 只能是 {MODE_SKIP} / {MODE_UPDATE}，实际 {mode!r}")

    rep = ImportReport(path=str(path), dry_run=dry_run, mode=mode)
    rows, rep.header_skipped = parse_roster_file(path)
    rep.total = len(rows)

    for lineno, no, name, dept in rows:
        item = ImportRowResult(line=lineno, student_no=no, name=name, dept=dept)

        if not no:
            item.action = "error"
            item.message = "学号为空"
        elif not name:
            item.action = "error"
            item.message = "姓名为空"
        else:
            exists = person_repo.exists(conn, no)
            if not exists:
                item.action = "add"
                if not dry_run:
                    try:
                        person_repo.create_person(conn, no, name, dept)
                    except Exception as exc:
                        item.action = "error"
                        item.message = f"新增失败：{exc}"
            elif mode == MODE_UPDATE:
                item.action = "update"
                if not dry_run:
                    try:
                        person_repo.update_info(conn, no, name=name, dept=dept)
                    except Exception as exc:
                        item.action = "error"
                        item.message = f"更新失败：{exc}"
            else:
                item.action = "skip"
                item.message = "学号已存在"

        if item.action == "add":
            rep.added += 1
        elif item.action == "update":
            rep.updated += 1
        elif item.action == "skip":
            rep.skipped += 1
        else:
            rep.errors += 1
        rep.rows.append(item)

    return rep


# 兼容别名：v2.8 时这个函数只吃 CSV，名字就叫 import_csv；
# v2.8.1 起支持 Excel，主名字改为 import_roster。旧调用继续可用。
import_csv = import_roster
