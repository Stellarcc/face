-- 人脸识别系统 · 建表 SQL
-- 设计依据：人脸识别系统_设计方案.md 7.2 节
-- 注意：PRAGMA 由 db.py 在连接时执行（每个连接都要设）

CREATE TABLE IF NOT EXISTS person (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_no  TEXT    NOT NULL UNIQUE,
    name        TEXT    NOT NULL,
    dept        TEXT,
    face_status TEXT    NOT NULL DEFAULT 'active',   -- active / disabled
    created_at  TEXT    NOT NULL,
    -- ↓ v3.0 新增（双端对齐）：与 Web 端 students 表同名字段，便于名单同步
    --   全部可空，旧数据自动为 NULL，不影响任何现有查询
    gender      TEXT,                                -- 男 / 女
    class_name  TEXT,                                -- 班级，如 计科2301
    major       TEXT,                                -- 专业，如 计算机科学与技术
    phone       TEXT,                                -- 联系方式
    web_sync_at TEXT                                 -- 最后一次从 Web 端同步的时间；NULL = 本地录入/导入
);

CREATE TABLE IF NOT EXISTS face_feature (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL,
    feature   BLOB    NOT NULL,                      -- 128 维 float32
    quality   REAL,                                  -- 检测置信度
    -- 采集时的姿态桶：'front' / 'left' / 'right'；NULL = 旧样本（v2.4 前未标注）
    -- 用途：录入页的「正脸3 + 左1 + 右1」配额判定与样本槽位展示
    pose      TEXT,
    FOREIGN KEY (person_id) REFERENCES person(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS face_photo (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id    INTEGER NOT NULL,
    raw_path     TEXT,                               -- 相对路径
    aligned_path TEXT,
    FOREIGN KEY (person_id) REFERENCES person(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS attendance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id     INTEGER NOT NULL,
    ts            TEXT    NOT NULL,                  -- ISO8601
    session_key   TEXT    NOT NULL,                  -- 2026-10-12-AM
    method        TEXT    NOT NULL DEFAULT 'face',
    similarity    REAL,
    runner_up_sim REAL,                              -- 诊断用
    sharpness     REAL,                              -- 诊断用
    brightness    REAL,                              -- 诊断用
    FOREIGN KEY (person_id) REFERENCES person(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_att_unique
    ON attendance(person_id, session_key);
CREATE INDEX IF NOT EXISTS idx_feature_person ON face_feature(person_id);
CREATE INDEX IF NOT EXISTS idx_attendance_ts  ON attendance(ts);
CREATE INDEX IF NOT EXISTS idx_att_session    ON attendance(session_key);
