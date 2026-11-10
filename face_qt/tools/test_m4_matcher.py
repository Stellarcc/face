"""M4-1 自检：core/matcher.py（1:N 匹配 / 拒识 / gap / person 聚合）。

不碰数据库、不碰摄像头、不碰 Qt —— matcher 是纯计算，这里就用合成向量测。
覆盖实施方案 T4-1~T4-5 与验收 A4-3 / A4-4 / A4-11 的逻辑内核。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from core import config as C
from core.matcher import (
    Matcher, MatchResult, Candidate, match_feature, aggregate_by_person,
)
from core.recognizer import l2_normalize

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


print("=== M4-1 core/matcher.py 自检 ===")
DIM = C.Recognize.FEATURE_DIM


# ---------------------------------------------------------------- 工具
def rand_feat(seed=None):
    """随机 128 维单位向量。"""
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(DIM).astype(np.float32))


def feat_near(base, cos, seed=None):
    """构造一个与 base 余弦相似度≈cos 的单位向量（用于仿真"同人/不同人"）。"""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM).astype(np.float32)
    v = v - float(np.dot(v, base)) * base          # 取正交分量
    v = l2_normalize(v)
    s = float(np.sqrt(max(0.0, 1.0 - cos * cos)))
    return l2_normalize(cos * base + s * v)


print("\n[1] 构造与基本属性")
a = rand_feat(1)
b = rand_feat(2)
c = rand_feat(3)
feats = [a, a, b, c]                              # A 两张、B 一张、C 一张
meta = [
    {"person_id": 1, "name": "张明", "student_no": "202311619"},
    {"person_id": 1, "name": "张明", "student_no": "202311619"},
    {"person_id": 2, "name": "李雷", "student_no": "202311620"},
    {"person_id": 3, "name": "韩梅梅", "student_no": "202311621"},
]
m = Matcher(feats, meta)
check("n_features = 4", m.n_features == 4, str(m.n_features))
check("n_persons = 3", m.n_persons == 3, str(m.n_persons))
check("gallery 形状 (4,128)", m.gallery.shape == (4, DIM), str(m.gallery.shape))
check("gallery C 连续", m.gallery.flags["C_CONTIGUOUS"])
check("not empty", not m.empty)
_snapshot = m.meta
_snapshot.append({"injected": True})
check("meta 是副本（改返回值不影响内部）", len(m.meta) == 4, str(len(m.meta)))


print("\n[2] ★ 按 person 聚合（T4-1 的核心设计决策）")
# 同一人的 5 张样本彼此相似度极高 → 若按"行"排 top1/top2，gap 恒为 0（假 gap）
same = [feat_near(a, 0.95, seed=10 + i) for i in range(5)]   # 同人 5 张
other = feat_near(a, 0.20, seed=99)                          # 另一人，很不同
f2 = same + [other]
m2 = [{"person_id": 1, "name": "A", "student_no": "1"}] * 5 + \
     [{"person_id": 2, "name": "B", "student_no": "2"}]
agg = aggregate_by_person(np.array([0.95, 0.94, 0.93, 0.96, 0.92, 0.20]), [1, 1, 1, 1, 1, 2])
check("聚合后只剩 2 个候选人", len(agg) == 2, str(len(agg)))
check("每人取最高相似度（A=0.96）", abs(agg[0].sim - 0.96) < 1e-5, str(agg[0].sim))
check("n_samples 统计正确（A=5）", agg[0].n_samples == 5, str(agg[0].n_samples))
check("按相似度降序", agg[0].sim >= agg[1].sim)

mat2 = Matcher(f2, m2)
r2 = mat2.match(a)
check("★ 同人 5 张不会制造假 gap（gap≈0.76 而非 0）",
      r2.gap > 0.5, f"gap={r2.gap:.3f}")
check("命中 A 而不是被自家样本挤掉", r2.matched and r2.name == "A", r2.message)
check("runner_up 是另一个人 B（不是同人的第 2 张）",
      r2.runner_up_name == "B", r2.runner_up_name)


print("\n[3] 命中 / 拒识 / 边界（T4-3，A4-3 / A4-4）")
mat1 = Matcher([a], [{"person_id": 9, "name": "张三", "student_no": "9"}])
r_hit = mat1.match(a)
check("自己匹配自己 → 命中", r_hit.matched, r_hit.message)
check("相似度≈1.0", r_hit.similarity > 0.999, str(r_hit.similarity))
check("置信=sure（≥0.60）", r_hit.confidence == "sure", r_hit.confidence)
check("code=OK", r_hit.code == "OK", r_hit.code)

# 陌生人：与库里所有人都很低 → 拒识
mat3 = Matcher([a, b, c], meta[:1] + [
    {"person_id": 2, "name": "李雷", "student_no": "2"},
    {"person_id": 3, "name": "韩梅梅", "student_no": "3"}])
stranger = np.random.default_rng(777).standard_normal(DIM).astype(np.float32)
stranger = l2_normalize(stranger)
r_unk = mat3.match(stranger)
check("★ 陌生人被拒识（A4-3/A4-4）", not r_unk.matched, r_unk.message)
check("拒识 code=UNKNOWN", r_unk.code == "UNKNOWN", r_unk.code)
check("拒识不暴露姓名", r_unk.name == "" and r_unk.person_id is None,
      f"{r_unk.name!r}/{r_unk.person_id}")

# 反复 10 次陌生脸，全部拒识（A4-4 的"10 次"）
n_rej = 0
for i in range(10):
    v = l2_normalize(np.random.default_rng(1000 + i).standard_normal(DIM).astype(np.float32))
    if not mat3.match(v).matched:
        n_rej += 1
check("★ 10 张陌生脸全部拒识（A4-4）", n_rej == 10, f"{n_rej}/10")

# 边界地带：相似度落在 [THRESHOLD, THRESHOLD_LIKELY)
# ★ 不写死数字：阈值会随实测定档变化（v2.9 已从出厂 0.363 → 0.43），
#   写死 0.40 会在阈值上调后变成"低于阈值"，测试就假失败了。
#   取区间中点，两端各留 0.035 余量（feat_near 构造的是近似值）。
_mid_sim = (C.Recognize.THRESHOLD + C.Recognize.THRESHOLD_LIKELY) / 2
mid = feat_near(a, _mid_sim, seed=55)
r_mid = mat1.match(mid)
check(f"边界地带仍算命中（{_mid_sim:.2f} ≥ THRESHOLD {C.Recognize.THRESHOLD}）",
      r_mid.matched, r_mid.message)
check("边界带 code=LOW 且 confidence=borderline",
      r_mid.code == "LOW" and r_mid.confidence == "borderline",
      f"{r_mid.code}/{r_mid.confidence}")

# 明确低于阈值 → 拒识
low = feat_near(a, 0.30, seed=56)
r_low = mat1.match(low)
check("低于阈值 → 拒识", not r_low.matched, r_low.message)


print("\n[4] 相似脸 gap 判断（T4-4，A4-11）")
# 两个人的特征都与 query 很像（差距 < 0.08）→ 触发人工确认
base = rand_feat(20)
p1 = feat_near(base, 0.80, seed=21)
p2 = feat_near(base, 0.76, seed=22)
mg = Matcher([p1, p2], [
    {"person_id": 1, "name": "同学甲", "student_no": "1"},
    {"person_id": 2, "name": "同学乙", "student_no": "2"}])
rg = mg.match(base)
check("两张相似脸 → uncertain=True（A4-11）", rg.uncertain, f"gap={rg.gap:.3f}")
check("提示里点名第二相似的人", "同学乙" in rg.message, rg.message)
check("gap < GAP_MIN", rg.gap < C.Recognize.GAP_MIN, f"{rg.gap:.3f}")

# gap 足够大 → 不触发
p3 = feat_near(base, 0.30, seed=23)
mg2 = Matcher([p1, p3], [
    {"person_id": 1, "name": "同学甲", "student_no": "1"},
    {"person_id": 2, "name": "路人", "student_no": "2"}])
rg2 = mg2.match(base)
check("gap 足够大 → 不触发人工确认", not rg2.uncertain, f"gap={rg2.gap:.3f}")
check("gap 达标时 message 直接给结论", "同学甲" in rg2.message, rg2.message)


print("\n[5] 空库 / 异常输入（防御性）")
m_empty = Matcher(None, None)
check("空库 empty=True", m_empty.empty)
check("空库 n_persons=0", m_empty.n_persons == 0)
check("空库 gallery 形状 (0,128)", m_empty.gallery.shape == (0, DIM))
r_empty = m_empty.match(a)
check("空库匹配不炸", r_empty.code == "EMPTY", r_empty.code)
check("空库提示先录入", "录入" in r_empty.message, r_empty.message)

check("None 特征 → ERR 不抛", Matcher([a], meta[:1]).match(None).code == "ERR")
check("维度错误 → ERR 不抛", Matcher([a], meta[:1]).match(np.zeros(5, np.float32)).code == "ERR")
check("标量特征 → ERR 不抛", Matcher([a], meta[:1]).match(3.14).code == "ERR")

# meta 与 features 长度不符 → 明确报错（不能让 sims 下标串位）
try:
    Matcher([a, b], meta[:1])
    check("meta 长度不符应报错", False)
except ValueError:
    check("meta 长度不符应报错", True)
except Exception as e:
    check("meta 长度不符应报错（类型）", False, repr(e))


print("\n[6] 纯函数 match_feature / similarity")
rf = match_feature(a, [a, b], [
    {"person_id": 1, "name": "甲", "student_no": "1"},
    {"person_id": 2, "name": "乙", "student_no": "2"}])
check("纯函数接口可用", rf.matched and rf.name == "甲", rf.message)
check("similarity(a,a)≈1", abs(Matcher.similarity(a, a) - 1.0) < 1e-6)
check("similarity 对非单位向量也成立",
      abs(Matcher.similarity(a * 7.0, a * 3.0) - 1.0) < 1e-5)
check("similarity(a,b) 远小于 1", Matcher.similarity(a, b) < 0.5,
      str(Matcher.similarity(a, b)))


print("\n[7] ★ 性能：gallery 缓存是实例属性（6.6 失效模式 #4）")
import time
# 40 人 × 5 张 = 200 行
big_feats = []
big_meta = []
for pid in range(1, 41):
    for k in range(5):
        big_feats.append(feat_near(rand_feat(pid), 0.9, seed=pid * 100 + k))
        big_meta.append({"person_id": pid, "name": f"人{pid}", "student_no": str(pid)})
mbig = Matcher(big_feats, big_meta)
check("200 行 gallery 建立", mbig.n_features == 200, str(mbig.n_features))
check("40 个人", mbig.n_persons == 40, str(mbig.n_persons))

t0 = time.perf_counter()
for _ in range(200):
    mbig.match(big_feats[0])
dt = (time.perf_counter() - t0) / 200 * 1000

# ★ 断言要抗负载：单次测量在 CI/回归里（前一个脚本刚跑完）会抖动。
#   这里取 5 批的中位数，并把门槛定在 A4-9 的真实预算上：
#   ≥20 FPS ⇒ 每帧 50 ms。缓存的目的是「不倒 3 FPS」，1 ms 只是参考值。
_samples = []
for _ in range(5):
    ta = time.perf_counter()
    for _ in range(100):
        mbig.match(big_feats[0])
    _samples.append((time.perf_counter() - ta) / 100 * 1000)
dt_med = sorted(_samples)[len(_samples) // 2]
check("★ 单帧匹配远低于 20 FPS 预算（50 ms，缓存生效不倒 3 FPS）",
      dt_med < 10.0, f"中位 {dt_med:.3f} ms/帧（首测 {dt:.3f} ms）")

# 对照：每帧重建矩阵会慢多少
t0 = time.perf_counter()
for _ in range(50):
    Matcher(big_feats, big_meta).match(big_feats[0])
dt_rebuild = (time.perf_counter() - t0) / 50 * 1000
check("重建比缓存慢（证明缓存有意义）", dt_rebuild > dt_med,
      f"{dt_rebuild:.3f} ms vs 缓存 {dt_med:.3f} ms")


print("\n[8] reload 语义（不连真库，用假 conn 验证接口）")
class _FakeConn:
    pass


import repository.feature_repo as _fr
_orig = _fr.load_gallery
try:
    _fr.load_gallery = lambda conn: ([a, b], [
        {"person_id": 1, "name": "甲", "student_no": "1"},
        {"person_id": 2, "name": "乙", "student_no": "2"}])
    m_r = Matcher(None, None)
    n = m_r.reload(_FakeConn())
    check("reload 返回特征行数", n == 2, str(n))
    check("reload 后 n_persons=2", m_r.n_persons == 2, str(m_r.n_persons))
    check("reload 后能匹配", m_r.match(a).matched)
    # 空库 reload
    _fr.load_gallery = lambda conn: (
        np.zeros((0, DIM), np.float32), [])
    m_r.reload(_FakeConn())
    check("reload 空库 → empty", m_r.empty)
finally:
    _fr.load_gallery = _orig


print(f"\n=== 结果：{PASS} 通过 / {FAIL} 失败 ===")
sys.exit(1 if FAIL else 0)
