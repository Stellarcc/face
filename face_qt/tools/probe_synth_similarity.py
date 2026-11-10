# -*- coding: utf-8 -*-
"""找出去重阈值 0.92 下，多大的帧间噪声能实现"不动 5 秒存 3 张"。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, cv2
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer, l2_normalize
from core import config as C

det = FaceDetector(); rec = FaceRecognizer()

def synth(w=640,h=480,pupil=11):
    img = np.full((h,w,3),190,np.uint8); cx,cy=w//2,h//2
    cv2.ellipse(img,(cx,cy),(110,145),0,0,360,(205,215,228),-1)
    for sx in (-1,1):
        exx,eyy=cx+sx*42,cy-28
        cv2.ellipse(img,(exx,eyy),(20,12),0,0,360,(255,255,255),-1)
        cv2.circle(img,(exx,eyy),pupil,(45,45,45),-1)
        cv2.circle(img,(exx,eyy),int(pupil*0.45),(10,10,10),-1)
    cv2.ellipse(img,(cx,cy+22),(14,24),0,0,360,(170,180,195),-1)
    cv2.ellipse(img,(cx,cy+72),(38,14),0,0,180,(110,70,80),3)
    for k in range(3):
        cv2.line(img,(cx-55,cy-70+k*6),(cx+55,cy-70+k*6),(150,160,175),1)
    return img

base = synth()
lm = det.landmarks_of(det.detect(base)[0])
f0 = rec.feature(base, lm)

print("SFace 特征在轻微扰动下的余弦相似度：")
print(f"{'扰动类型':28s} {'相似度':>8s} {'是否<0.92(可入库)':>18s}")
print("-"*60)

def test(tag, img):
    f = rec.feature(img, det.landmarks_of(det.detect(img)[0]))
    s = float(np.dot(f0, f))
    print(f"{tag:28s} {s:8.4f} {'✅ 可入库' if s < 0.92 else '❌ 判重复':>18s}")
    return s

rng = np.random.RandomState(0)
for amp in [1,2,3,5,8,12,16,20,25,30]:
    n = rng.randint(-amp, amp+1, base.shape).astype(np.int16)
    img = np.clip(base.astype(np.int16)+n, 0, 255).astype(np.uint8)
    test(f"噪声 amp={amp}", img)

print()
for beta in [2,3,5,8,12,20]:
    test(f"亮度 beta=+{beta}", cv2.convertScaleAbs(base, alpha=1.0, beta=beta))

print()
# 轻微旋转（模拟头部微动）
h, w = base.shape[:2]
for ang in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
    M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1.0)
    img = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    test(f"旋转 {ang}°", img)

print()
# 轻微平移
for dx in [1,2,3,4,6,8]:
    M = np.float32([[1,0,dx],[0,1,0]])
    img = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    test(f"平移 {dx}px", img)
