"""core.liveness —— 单目「动作指令」活体检测（防照片 / 视频翻拍）。

设计依据：2026-10-16 用户需求（对齐学校门禁的防伪能力）。
配置：core/config.py 的 class Liveness。

────────────────────────────────────────────────────────────
原理
────────────────────────────────────────────────────────────
系统**随机**下发一个动作指令（向左转头 / 向右转头 / 张嘴），用户必须
当场完成；静态照片不会动、预录视频只会重复固定动作 —— 两者都无法
响应「随机」指令，这就是最经济的一道防线。

为什么不做「静默活体」（纹理 / 摩尔纹分析）：
    静默活体要训练一个判别模型，本项目坚持纯 OpenCV
    （无 torch / 无 onnxruntime），所以走随机动作挑战。

────────────────────────────────────────────────────────────
★ v2.2 加固：为什么"整套动作照片"骗不过去了
────────────────────────────────────────────────────────────
v2.1 只校验「最终姿态」，被用户实测绕过：相册里各存一张
正脸 / 张嘴 / 左转 / 右转，提示哪个动作就换哪张。
修正的依据 —— 真正要证的不是"**现在**是不是这个姿势"，
而是"这个姿势是**当场、连续**做出来的"。三条加固（见 `update()`）：
    ① 必须从「中性姿态」出发（首帧即达成 → 不算）
    ② 逐帧连续：单帧变化超上限 → 判画面硬切，重置进度
    ③ yaw 类动作要求双眼连线保持水平（防「旋转照片」伪造转头）

★ v2.5 打卡后「冷却」（2026-10-16）
    用户实测反馈：「动作做完、识别好了，**不要又弹指令**」。
    真因：打卡成功那一刻直接 reset() → 立刻又出一道题。
    现在改为：同一个人留在镜头前 → `refresh_pass()` 续期、不弹新指令；
    直到镜头前换成一个「尚未打卡的人」才 reset() 重新出题
    （换人由 1:N 匹配发现，见 attend_service）。开关：`Liveness.HOLD_AFTER_MARK`。

★ 诚实边界：这三条挡得住"照片集 / 硬切"，但**挡不住**连续回放
  真人做动作的**视频**（那需要静默式活体或 3D/IR 硬件）。见设计方案 6.7。

────────────────────────────────────────────────────────────
能测 & 不能测（受 YuNet 只给 5 个关键点的限制）
────────────────────────────────────────────────────────────
    YuNet 关键点 = [右眼, 左眼, 鼻尖, 右嘴角, 左嘴角]
    · 能测：转头 —— 鼻尖相对双眼中点的**带符号**横向偏移 / 脸宽
    · 能测：张嘴 —— 鼻尖到两嘴角中点的垂直距离 / 脸高（相对本回合最小值增大）
    · 不能测：眨眼 —— 没有眼睑上下点，算不出 EAR。故此模块不含眨眼。

────────────────────────────────────────────────────────────
方向说明（重要）
────────────────────────────────────────────────────────────
判定用的是**画面坐标**（水平镜像已在采集端 capture.py 完成）。
开启镜像预览（默认）时「向左转头」与用户直觉一致（像照镜子）；
关镜像时用户盯着预览里的动态反馈做动作即可，文案无需改。

────────────────────────────────────────────────────────────
可测试性（沿用本项目「测试即验收」铁律）
────────────────────────────────────────────────────────────
本模块**不依赖 OpenCV、不依赖摄像头**：喂进来的只是 5 个关键点坐标。
所以 tools/test_liveness.py 可以用构造的坐标序列把状态机测穿，
不需要真人视频 —— 这与 M3/M4 用打桩 recognizer 测门控是同一套思路。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from core import config as C

# ----------------------------------------------------------------
# 动作标识
# ----------------------------------------------------------------
ACTION_LEFT = "left"          # 向画面左侧转头 → 带符号 yaw 为负
ACTION_RIGHT = "right"        # 向画面右侧转头 → 带符号 yaw 为正
ACTION_MOUTH = "open_mouth"   # 张嘴 → 嘴部下沉量超过基线

ACTION_POOL = (ACTION_LEFT, ACTION_RIGHT, ACTION_MOUTH)

# 界面文案（箭头辅助，避免左右歧义）
ACTION_CN = {
    ACTION_LEFT: "请向左转头 ←",
    ACTION_RIGHT: "请向右转头 →",
    ACTION_MOUTH: "请张开嘴 ○",
}


# ================================================================
# 状态
# ================================================================
@dataclass
class LivenessState:
    """一帧的活体状态。界面只看这个对象。"""

    passed: bool = False          # 是否已通过全部动作
    challenge: str = ""           # 当前动作标识（left/right/open_mouth）
    challenge_cn: str = ""        # 当前动作中文
    hint: str = ""                # 完整提示（含组合序号），直接显示
    progress: float = 0.0         # 当前动作完成度 0.0~1.0
    action_index: int = 0         # 当前是第几个动作（0 基）
    n_actions: int = 0            # 总共几个动作
    yaw: float = 0.0              # 本帧带符号横向偏移（诊断）
    mouth: float = 0.0            # 本帧嘴部下沉量（诊断）
    reason: str = ""              # 备注（超时换动作 / 未检测到脸 / 通过）

    @property
    def busy(self) -> bool:
        """是否正在等待用户完成动作。"""
        return not self.passed


# ================================================================
# 几何量（纯函数，便于单测）
# ================================================================
def signed_yaw(landmarks, face_w: float) -> float:
    """鼻尖相对双眼中点的横向偏移 / 脸宽（**带符号**）。

    正 → 鼻尖在双眼中点右侧（≈向左转头时的画面表现，见模块 docstring）；
    负 → 鼻尖在双眼中点左侧。

    注意 `face_metrics.nose_offset_ratio` 取的是**绝对值**（门控 G4 只看幅度），
    这里要方向，所以自己算一遍带符号的。
    """
    if landmarks is None or len(landmarks) < 3 or face_w <= 1e-6:
        return 0.0
    eye_mid_x = (float(landmarks[0][0]) + float(landmarks[1][0])) / 2.0
    nose_x = float(landmarks[2][0])
    return (nose_x - eye_mid_x) / float(face_w)


def mouth_open_ratio(landmarks, face_h: float) -> float:
    """鼻尖到两嘴角中点的**垂直**距离 / 脸高。

    闭嘴 → 约为脸高的 0.25~0.35；张嘴 → 嘴角随下唇下移，该值增大。
    绝对值因人而异，本模块只用它**相对本回合最小值**的增量判张嘴。
    """
    if landmarks is None or len(landmarks) < 5 or face_h <= 1e-6:
        return 0.0
    mouth_mid_y = (float(landmarks[3][1]) + float(landmarks[4][1])) / 2.0
    nose_y = float(landmarks[2][1])
    return (mouth_mid_y - nose_y) / float(face_h)


def eye_roll_deg(landmarks) -> float:
    """左右眼连线与水平线的夹角（绝对值，度）。

    真实「转头（yaw）」时双眼连线基本保持水平（roll 小）；
    而**旋转一张正面照片**也能伪造出 yaw 变化，代价是 roll 同时变大 ——
    所以做 yaw 类动作时要求 roll 足够小，单看 yaw 会被"转照片"骗过。
    """
    if landmarks is None or len(landmarks) < 2:
        return 0.0
    dx = float(landmarks[1][0]) - float(landmarks[0][0])
    dy = float(landmarks[1][1]) - float(landmarks[0][1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return float(abs(math.degrees(math.atan2(dy, dx))))


# ================================================================
# 会话（状态机）
# ================================================================
class LivenessSession:
    """一次「活体挑战」的状态机。

    生命周期：
        sess = LivenessSession()
        每帧：st = sess.update(landmarks, face_w, face_h)
              st.passed ? 放行 : 按 st.hint 提示用户
        打卡成功后：sess.refresh_pass() 冷却（同一人继续免做动作）
        换人 / 需要重新校验时：sess.reset()  重新随机出题

    Args:
        n_actions: 覆盖 config 的动作个数。
        rng:       随机源（测试注入固定种子即得确定性）。
    """

    def __init__(self, *, n_actions: int | None = None, rng=None):
        self._n = int(n_actions if n_actions is not None else C.Liveness.N_ACTIONS)
        self._rng = rng if rng is not None else random.Random()
        self.reset()

    # ------------------------------------------------------------ 出题
    def reset(self) -> None:
        """重新随机抽题，回到「等待动作」状态。"""
        cfg = C.Liveness
        k = max(1, min(self._n, len(ACTION_POOL)))
        self._actions: list[str] = self._rng.sample(list(ACTION_POOL), k)
        self._idx = 0
        self._hold = 0                 # 当前动作已连续达成帧数
        self._frames = 0               # 当前动作已耗时帧数
        self._since_pass = 0           # 通过后经过的帧数（TTL 用）
        self._passed = False
        self._mouth_floor = float("inf")   # 本回合嘴部下沉最小值（基线）
        self._reason = ""
        self._last_yaw = 0.0
        self._last_mouth = 0.0
        # ★ 反照片集加固（v2.2）：必须从「中性」出发 + 逐帧连续
        self._rest_seen = False        # 本动作开始后是否观察到过中性姿态
        self._prev_yaw = None          # 上一帧 yaw（用于判「硬切」）
        self._prev_mouth = None
        self._jumped = False           # 本帧是否检测到硬切
        self._timeout_frames = max(1, int(cfg.TIMEOUT_SEC * cfg.ASSUMED_FPS))
        self._ttl_frames = max(1, int(cfg.PASS_TTL_SEC * cfg.ASSUMED_FPS))

    def refresh_pass(self) -> None:
        """刷新「已通过」的有效期，**不重新出题**。

        用途：service 层的**打卡冷却**（`config.Liveness.HOLD_AFTER_MARK`）——
        刚打卡成功的人还站在镜头前时，不能因为 `PASS_TTL_SEC` 到期就突然
        又弹一道动作指令（用户实测反馈：「识别好了不要又弹指令」）。

        为什么不削弱防伪：
            reset 的时机并没有被取消，只是从「打卡那一刻」推迟到
            「镜头前换成一个尚未打卡的人那一刻」—— 换人由 1:N 匹配发现
            （见 `attend_service._rearm_if_person_changed`）。对同一个已打卡的
            人谈「顶包」没有意义：他本时段不会再被写第二条考勤。
        """
        if self._passed:
            self._since_pass = 0

    def grant_pass(self, reason: str = "") -> None:
        """直接置为「已通过」—— **免做动作**。

        唯一合法用途：**本时段已经打过卡的人**再站到镜头前 ——
        他不会再产生新考勤记录（时段唯一索引兜底），要求他做动作毫无收益，
        只会让用户以为"识别好了还要重做"。

        ★ 绝不要用它去放过一个**需要新打卡**的人 —— 那等于关掉活体。
          服务层只在 `attend_service._courtesy_skip_challenge()` 里、
          且**匹配确认此人已在本时段记录过**的前提下调用它。
        """
        self._passed = True
        self._since_pass = 0
        self._reason = reason or "活体通过"

    # ------------------------------------------------------------ 每帧
    def update(self, landmarks, face_w: float, face_h: float = 0.0) -> LivenessState:
        """喂一帧的关键点，推进状态机。"""
        cfg = C.Liveness

        # 已通过：只跑 TTL 倒计时
        if self._passed:
            self._since_pass += 1
            if self._since_pass > self._ttl_frames:
                self.reset()
                self._reason = "活体通过已超时，请重新完成动作"
            return self._state()

        if landmarks is None or len(landmarks) < 5 or face_w <= 1e-6:
            self._hold = 0
            return self._state(reason=self._reason or "未检测到完整人脸")

        self._frames += 1
        yaw = signed_yaw(landmarks, face_w)
        fh = face_h if face_h > 1e-6 else face_w
        mouth = mouth_open_ratio(landmarks, fh)
        roll = eye_roll_deg(landmarks)

        # ── 加固① 反硬切：单帧变化过大 = 换照片 / 切画面 ──────────
        #   真实动作是**连续**的（转头耗时几百毫秒、跨好几帧），
        #   而"提示后换一张已做好动作的照片"是**一帧之内**的跳变。
        self._jumped = False
        if self._prev_yaw is not None and abs(yaw - self._prev_yaw) > cfg.MAX_YAW_STEP:
            self._jumped = True
        if self._prev_mouth is not None and abs(mouth - self._prev_mouth) > cfg.MAX_MOUTH_STEP:
            self._jumped = True
        self._prev_yaw, self._prev_mouth = yaw, mouth
        if self._jumped:
            self._hold = 0
            self._rest_seen = False          # 硬切后必须重新从静止开始
            self._reason = "检测到画面跳变（疑似更换照片）"

        # 用「运行最小值」当基线，省掉「先静止几秒采基线」的等待
        if mouth < self._mouth_floor:
            self._mouth_floor = mouth
        self._last_yaw, self._last_mouth = yaw, mouth

        action = self._actions[self._idx]

        # ── 加固② 反「首帧即达成」：必须先在中性姿态待过 ──────────
        #   一上来就给出"已转头 / 已张嘴"的画面 → 没见到从静止到动作的
        #   过程 → 不算「当场做出来的」。
        if action == ACTION_MOUTH:
            if (mouth - self._mouth_floor) <= cfg.MOUTH_DELTA * 0.5:
                self._rest_seen = True
        elif abs(yaw) <= cfg.YAW_REST:
            self._rest_seen = True

        # ── 加固③ 反「旋转照片」：yaw 类动作要求双眼连线保持水平 ────
        roll_ok = roll <= cfg.ROLL_MAX_DEG
        achieved = (self._rest_seen and roll_ok
                    and self._achieved_raw(action, yaw, mouth, cfg))
        if achieved:
            self._hold += 1
            if self._hold >= cfg.HOLD_FRAMES:
                self._advance()
            else:
                self._reason = ""        # 正常推进 → 清掉旧的告警文案
        else:
            self._hold = 0

        # 超时 → 换一道题（不硬失败，保持流程顺畅；攻击者仍过不了）
        if not self._passed and self._frames > self._timeout_frames:
            self._reroll()

        return self._state(yaw=yaw, mouth=mouth)

    # ------------------------------------------------------------ 内部
    def _achieved_raw(self, action: str, yaw: float, mouth: float, cfg) -> bool:
        """**纯姿态**判定：此刻姿势到不到位。

        注意这只是"姿势对不对"，**不含**「是否当场做出来」的加固判断
        （中性起点 / 连续无跳变 / 滚转角），那三条由 `update()` 施加。
        单独看它会被"一整套动作照片"绕过（v2.1 的教训）。
        """
        if action == ACTION_LEFT:
            return yaw <= -cfg.YAW_THRESHOLD
        if action == ACTION_RIGHT:
            return yaw >= cfg.YAW_THRESHOLD
        # 张嘴
        return (mouth - self._mouth_floor) >= cfg.MOUTH_DELTA

    def _progress_of(self, action: str) -> float:
        cfg = C.Liveness
        if action == ACTION_LEFT:
            return min(max(-self._last_yaw, 0.0) / cfg.YAW_THRESHOLD, 1.0)
        if action == ACTION_RIGHT:
            return min(max(self._last_yaw, 0.0) / cfg.YAW_THRESHOLD, 1.0)
        inc = self._last_mouth - self._mouth_floor
        return min(max(inc, 0.0) / cfg.MOUTH_DELTA, 1.0)

    def _advance(self) -> None:
        """当前动作完成 → 进入下一个，或整体通过。"""
        self._idx += 1
        self._hold = 0
        self._frames = 0
        self._mouth_floor = float("inf")
        self._rest_seen = False
        self._prev_yaw = None
        self._prev_mouth = None
        self._reason = ""
        if self._idx >= len(self._actions):
            self._passed = True
            self._since_pass = 0
            self._reason = "活体通过"

    def _reroll(self) -> None:
        """超时 → 重新随机整道题。"""
        cfg = C.Liveness
        k = max(1, min(self._n, len(ACTION_POOL)))
        self._actions = self._rng.sample(list(ACTION_POOL), k)
        self._idx = 0
        self._hold = 0
        self._frames = 0
        self._mouth_floor = float("inf")
        self._reason = "动作超时，已更换动作"

    def _state(self, *, yaw=None, mouth=None, reason=None) -> LivenessState:
        if yaw is not None:
            self._last_yaw = yaw
        if mouth is not None:
            self._last_mouth = mouth
        n = len(self._actions)
        if self._passed:
            return LivenessState(
                passed=True, challenge="", challenge_cn="", hint="✅ 活体通过",
                progress=1.0, action_index=n, n_actions=n,
                yaw=self._last_yaw, mouth=self._last_mouth,
                reason=reason or self._reason,
            )
        action = self._actions[self._idx]
        hint = ACTION_CN[action]
        if n > 1:
            hint = f"（{self._idx + 1}/{n}）{hint}"
        return LivenessState(
            passed=False, challenge=action, challenge_cn=ACTION_CN[action],
            hint=hint, progress=self._progress_of(action),
            action_index=self._idx, n_actions=n,
            yaw=self._last_yaw, mouth=self._last_mouth,
            reason=reason or self._reason,
        )

    # ------------------------------------------------------------ 只读
    @property
    def passed(self) -> bool:
        return self._passed

    @property
    def actions(self) -> list[str]:
        return list(self._actions)

    @property
    def current_action(self) -> str:
        if self._passed or self._idx >= len(self._actions):
            return ""
        return self._actions[self._idx]

    @property
    def state(self) -> LivenessState:
        return self._state()
