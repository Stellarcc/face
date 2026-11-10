# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, cv2
from core.detector import FaceDetector
import face_metrics as fm

def synth(w=640,h=480,pupil=11):
    img=np.full((h,w,3),190,np.uint8); cx,cy=w//2,h//2
    cv2.ellipse(img,(cx,cy),(110,145),0,0,360,(205,215,228),-1)
    for sx in (-1,1):
        exx,eyy=cx+sx*42,cy-28
        cv2.ellipse(img,(exx,eyy),(20,12),0,0,360,(255,255,255),-1)
        cv2.circle(img,(exx,eyy),pupil,(45,45,45),-1)
    cv2.ellipse(img,(cx,cy+22),(14,24),0,0,360,(170,180,195),-1)
    cv2.ellipse(img,(cx,cy+72),(38,14),0,0,180,(110,70,80),3)
    return img

det=FaceDetector(); base=synth()
row=det.detect(base)[0]; roi=det.crop(base,row)
print("roi shape", roi.shape)
print("roi brightness", fm.brightness(roi))
print("roi sharpness", fm.sharpness(roi))
for d in [40,60,80,100,120,140,160,180]:
    dk=np.clip(roi.astype(np.int16)-d,0,255).astype(np.uint8)
    print(f"  -{d}: bright={fm.brightness(dk):7.1f} sharp={fm.sharpness(dk):7.1f}")
print()
for s in [30,50,70,90,110]:
    br=np.clip(roi.astype(np.int16)+s,0,255).astype(np.uint8)
    print(f"  +{s}: bright={fm.brightness(br):7.1f} sharp={fm.sharpness(br):7.1f}")
