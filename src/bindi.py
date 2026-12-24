"""Track the recorded red pigment. The previous frame guides selection only."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .ascii_art import raster


@dataclass
class Bindi:
    x: int
    y: int
    mask: np.ndarray
    tone: np.ndarray

    def patch(self, size, source, grid, tiles):
        """Render aligned glyphs locally, clipped to this frame's pigment coverage."""
        w,h = size
        width,height = source
        rows,cols = grid
        sh,sw = self.mask.shape
        x0,y0 = math.floor(self.x*w/width),math.floor(self.y*h/height)
        x1,y1 = math.ceil((self.x+sw)*w/width),math.ceil((self.y+sh)*h/height)
        y,x = np.mgrid[y0:y1,x0:x1].astype('f')
        u = ((x+.5)*width/w-self.x-.5).astype('f')
        v = ((y+.5)*height/h-self.y-.5).astype('f')
        alpha = cv2.remap(self.mask,u,v,cv2.INTER_LINEAR)
        alpha[cv2.remap(self.mask,u,v,cv2.INTER_NEAREST)==0] = 0
        light = cv2.remap(self.tone,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

        # Use the same cell centres and measured ASCII atlas as the portrait.
        i,j = int(self.x*cols/width),int(self.y*rows/height)
        nx = math.ceil((self.x+sw)*cols/width)-i
        ny = math.ceil((self.y+sh)*rows/height)-j
        gy,gx = np.mgrid[j:j+ny,i:i+nx].astype('f')
        cell = cv2.remap(self.tone,((gx+.5)*width/cols-self.x-.5).astype('f'),
                         ((gy+.5)*height/rows-self.y-.5).astype('f'),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        glyphs = raster(np.rint(193+62*cell).astype('uint8'),tiles)
        _,th,tw = tiles.shape
        ink = cv2.remap(glyphs,(((x+.5)*cols/w-i)*tw-.5).astype('f'),
                        (((y+.5)*rows/h-j)*th-.5).astype('f'),cv2.INTER_LINEAR)
        # Premultiplied BGRA, from vermilion through red to a soft pink highlight.
        gain = np.minimum(1,ink.astype('f')/180)*(alpha/255.)
        main = np.minimum(1,light*2)
        high = np.maximum(0,light*2-1)
        color = np.stack((38+30*main+26*high,23*main+54*high,230+25*main),axis=2)
        out = np.dstack((color*gain[:,:,None],alpha)).round().astype('uint8')
        return x0,y0,out


class BindiTracker:
    def __init__(self):
        self.center = None

    def detect(self,frame):
        h,w = frame.shape[:2]
        left,top = int(w*.39),int(h*.17)
        roi = frame[top:int(h*.45),left:int(w*.61)]
        b,g,r = cv2.split(roi.astype('int16'))
        # Reject warm skin and the dark neutral eyebrows even near a blink.
        pigment = np.minimum(r-g-76,r-b-68)
        valid = ((pigment>0)&(r>92)&(g<130)&(b<145)).astype('uint8')
        n,labels,stats,centers = cv2.connectedComponentsWithStats(valid)
        best = None
        for k in range(1,n):
            x,y,bw,bh,area = stats[k]
            if not (.00045*w*h <= area <= .004*w*h and .58<bw/bh<1.65
                    and area>.46*bw*bh):
                continue
            cx,cy = centers[k]
            target = self.center if self.center is not None else (w*.5-left,h*.32-top)
            distance = math.hypot(cx-target[0],cy-target[1])
            if self.center is not None and distance>.041*w:
                continue
            if best is None or distance<best[0]:
                best = distance,k
        if best is None:
            self.center = None
            return None
        k = best[1]
        self.center = centers[k]
        x,y,bw,bh,_ = stats[k]
        region = np.s_[y:y+bh,x:x+bw]
        inside = labels[region]==k
        mask = np.rint(np.clip(pigment[region]/14,0,1)*255*inside).astype('uint8')
        gray = cv2.cvtColor(roi[region],cv2.COLOR_BGR2GRAY).astype('f')
        tone = np.clip((gray-48)/54,0,1)
        return Bindi(int(left+x),int(top+y),mask,tone)
