"""service —— 业务编排层。

职责边界（见设计方案 8.3）：
- 不直接写 SQL（走 repository）；
- 不直接调 cv2 算法（走 core），只做文件 IO；
- 不 import PyQt6（界面自己订阅）。
"""

from . import enroll_service

__all__ = ["enroll_service"]
