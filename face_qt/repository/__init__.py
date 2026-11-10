"""repository —— 数据访问层。

职责边界（见设计方案 8.3）：
- 只做 SQL 与 BLOB 序列化/反序列化；
- 不含任何算法（不做归一化、不算相似度、不调 cv2）；
- 不 import PyQt6，不弹窗。

对外统一入口：
    from repository import db, person_repo, feature_repo, photo_repo, attendance_repo
"""

from . import db, person_repo, feature_repo, photo_repo, attendance_repo

__all__ = ["db", "person_repo", "feature_repo", "photo_repo", "attendance_repo"]
