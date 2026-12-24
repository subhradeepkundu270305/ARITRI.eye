"""A seeded trajectory per cell, shared by Canvas, GTK and the offline renderer."""
import numpy as np

LENGTH = 5.5
SEED = 271828


def ease(x):
    u = np.clip(x, 0, 1)
    return u*u*u*(10 + u*(-15 + 6*u))


def plan(rows, cols):
    """Return float32 tracks in grid units, in row-major destination order."""
    y, x = np.mgrid[:rows, :cols].reshape(2, -1)
    u, v = (x+.5)/cols, (y+.5)/rows
    rng = np.random.default_rng(SEED)
    a, b, c, d, e, f, g, h, j = rng.random((9, len(x)))
    # Two loose currents. Endpoints stay in the canvas, even on narrow windows.
    ox = np.clip(u + .18*(2*a-1) + .095*np.sin(6*v+2*u), .01, .99)
    oy = np.clip(v + .30*(2*b-1), 0, 1)
    # Leave the border clear, even at the peak of the bow.
    ox = .05 + .9*(.77*ox + .23*c)
    oy = .045 + .91*(.65*oy + .35*d)
    reach = np.where(j < .14, 1, .20+.54*g)
    dx, dy = (ox-u)*cols*reach, (oy-v)*rows*reach
    arc = (.045*np.sin(7*ox) + .032*(2*f-1))*rows
    # Structure travels in waves from the eyes and brows to the margins.
    distance = np.minimum(1, np.abs(np.abs(u-.49)-.30)*1.5 + np.abs(v-.54)*1.18)
    depart = 1.46 + .48*distance + .42*e
    arrive = 2.52 + 1.12*distance + .83*g
    appear = np.where(j < .14, j*10, depart+.72*(j-.14))
    resolve = 4 + .84*h
    temporary = np.floor(86 + 117*f)
    intensity = np.where(j < .14, .44+.49*c, .13+.24*c)
    return np.column_stack((dx,dy,arc,appear,depart,arrive,resolve,temporary,intensity)).astype('<f4')


class Assembly:
    def __init__(self, levels, glyphs):
        self.levels = levels.ravel()
        self.glyphs = glyphs
        self.rows, self.cols = levels.shape
        self.tracks = plan(*levels.shape)
        self.y, self.x = np.mgrid[:self.rows,:self.cols].reshape(2,-1)

    def positions(self, t):
        dx,dy,arc,appear,depart,arrive,resolve,temp,intensity = self.tracks.T
        travel = ease((t-depart)/(arrive-depart))
        detail = ease((t-resolve)/.66)
        # Slow drift while emerging, then follow a shallow bow into the grid.
        remaining = (1-travel)*(1+.045*(1-ease(t/1.6)))
        x = self.x + dx*remaining
        y = self.y + dy*remaining + 4*arc*travel*(1-travel)
        alpha = ease((t-appear)/.66)*(intensity+(1-intensity)*travel**3)
        mix = travel*(.69+.31*detail)
        return x,y,alpha,mix,temp.astype('uint8')

    def render(self, t, blit=None):
        """Bilinear glyph positioning with a max blend for crossing paths."""
        _, gh, gw = self.glyphs.shape
        width, height = self.cols*gw, self.rows*gh
        x,y,alpha,mix,temp = self.positions(t)
        if blit is not None:
            out = np.zeros((height,width),'uint8')
            blit(len(self.levels),width,height,gw,gh,self.glyphs,self.levels,temp,
                 x,y,alpha,mix,out)
            return out
        x *= gw
        y *= gh
        active = np.flatnonzero((alpha>0) & (self.levels>0))
        out = np.zeros((height+gh+1, width+gw+1), 'uint8')
        # Bound working memory even for 600-column exports.
        for offset in range(0,len(active),2048):
            i = active[offset:offset+2048]
            xx = x[i].clip(0,width-gw)
            yy = y[i].clip(0,height-gh)
            ix,iy = xx.astype('i'), yy.astype('i')
            fx = (xx-ix).astype('f')[:,None,None]
            fy = (yy-iy).astype('f')[:,None,None]
            blend = mix[i,None,None]
            tile = (self.glyphs[temp[i]]*(1-blend) + self.glyphs[self.levels[i]]*blend)
            tile *= alpha[i,None,None]
            patch = np.zeros((len(i),gh+1,gw+1),'f')
            patch[:,:gh,:gw] = tile*(1-fx)*(1-fy)
            patch[:,:gh,1:] += tile*fx*(1-fy)
            patch[:,1:,:gw] += tile*(1-fx)*fy
            patch[:,1:,1:] += tile*fx*fy
            dst = (iy*out.shape[1]+ix)[:,None,None]
            indices = dst + np.arange(gh+1,dtype='i')[None,:,None]*out.shape[1] + np.arange(gw+1,dtype='i')
            np.maximum.at(out.ravel(), indices, np.rint(patch).astype('uint8'))
        return out[:height,:width]


def accelerator():
    """Build the small optional blitter locally. The NumPy path works without cc."""
    import ctypes
    from pathlib import Path
    import subprocess
    import tempfile
    source = Path(__file__).with_name('sprites.c')
    try:
        with tempfile.TemporaryDirectory(dir=source.parent) as directory:
            target = str(Path(directory)/'sprites.so')
            subprocess.run(['cc','-O3','-std=c99','-fPIC','-shared',str(source),
                            '-o',target,'-lm'],check=True)
            library = ctypes.CDLL(target)
            fn = library.splat
    except (OSError, subprocess.CalledProcessError):
        return None
    fn.restype = None
    fn.argtypes = [ctypes.c_int]*5 + [
        np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
        for d in ('uint8','uint8','uint8','float64','float64','float32','float32','uint8')]
    fn.grid_ink = library.grid_ink
    fn.grid_ink.restype = None
    fn.grid_ink.argtypes = [ctypes.c_int]*4 + [
        np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
        for d in ('uint8','uint16','uint8')]
    return fn


class FlowAssembly(Assembly):
    """Live portrait only. Move the photographed cells along two curling streams."""
    def __init__(self, levels, glyphs, origins=None):
        import cv2

        self.levels = levels.ravel()
        self.glyphs = glyphs
        self.rows,self.cols = levels.shape
        y,x = np.mgrid[:self.rows,:self.cols].astype('f').reshape(2,-1)
        self.y,self.x = y.astype('d'),x.astype('d')
        u,v = (x+.5)/self.cols,(y+.5)/self.rows
        rng = np.random.default_rng(SEED)
        a,b,c,d,e,f = rng.random((6,x.size),dtype='f')
        side = np.where(u+.19*(a-.5)+.045*np.sin(8*v)<.5,-1.,1.).astype('f')
        # Draw the main eye and brow contours first. Resolve low-contrast skin last.
        coarse = cv2.GaussianBlur(levels,(11,7),2.6,sigmaY=1.45).ravel()
        edge = np.minimum(1,abs(self.levels.astype('f')-coarse)/56)
        focus = np.exp(-((abs(u-.5)-.30)/.18)**2-((v-.57)/.27)**2)
        priority = .61*focus+.39*edge
        wave = .5+.5*np.sin(8*u+4*v+side)
        self.depart = .04+.35*a+.12*wave-.09*priority
        self.arrive = np.minimum(.97,.68+.18*b+.12*wave-.29*priority)
        self.appear = np.maximum(0,self.depart-.09+.14*c)
        self.opacity = (.18+.48*d)*(.62+.38*priority)
        self.temp = np.rint(.45*coarse+.55*self.levels).astype('uint8')
        # Wide seed positions and bowed paths, with staggered longitudinal drift.
        ox = .5+side*(-.08+.58*e)+.07*np.sin(7*v+side)
        oy = .51+side*.21*np.sin(5*ox+side)+.56*(f-.5)
        self.dx = (np.clip(ox,.015,.985)-u)*self.cols
        self.dy = (np.clip(oy,.025,.975)-v)*self.rows
        self.bow = (.08*np.sin(6*u+5*v)+.09*(b-.5))*self.rows
        self.sweep = (.012*np.cos(8*v)+.017*side*c)*self.cols

        # A subset of the actual destination cells starts in the title strokes.
        # Follow the same trajectories as the rest once the streams have formed.
        self.title = None
        if origins is not None:
            active = np.flatnonzero(self.levels>80)
            count = min(len(active),len(origins))
            ids = rng.choice(active,count,replace=False)
            ids = ids[np.argsort(ox[ids])]
            points = origins[:count][np.argsort(origins[:count,0])]
            self.title = ids,points[:,0]*self.cols-.5,points[:,1]*self.rows-.5
            self.appear[ids] = -.25
            self.depart[ids] = .015+.15*a[ids]
            self.temp[ids] = np.maximum(self.temp[ids],155)
            self.opacity[ids] = .66+.27*b[ids]
            self.delay = .24*c[ids]
            self.lift = (.5-d[ids])*.13*self.rows

    def positions(self,t):
        phase = t/LENGTH
        fly = ease((phase-self.depart)/(self.arrive-self.depart))
        curve = 4*fly*(1-fly)
        x = self.x+self.dx*(1-fly)+self.sweep*curve
        y = self.y+self.dy*(1-fly)+self.bow*curve
        alpha = ease((phase-self.appear)/.16)*(self.opacity+(1-self.opacity)*fly**2)
        if self.title is not None and phase<.23:
            ids,tx,ty = self.title
            progress = 1+4*phase
            drift = ease((progress-self.delay)/1.02)
            x[ids] = tx+(x[ids]-tx)*drift
            y[ids] = ty+(y[ids]-ty)*drift+self.lift*(4*drift*(1-drift))
            show = ease((progress-.36*self.delay)/.29)
            alpha[ids] = show*(self.opacity[ids]+(1-self.opacity[ids])*fly[ids]**2)
        # Use actual atlas glyphs from the first frame, including the soft detail pass.
        mix = fly*np.float32(.62+.38*ease((phase-.63)/.36))
        return x,y,alpha,mix,self.temp
