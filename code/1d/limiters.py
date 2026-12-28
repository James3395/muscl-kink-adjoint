"""Family of limiters (configurable kink position r0 and jump delta)."""
import numpy as np


class Limiter:
    """Three limiters:
      minmod  : phi = max(0,min(1,r))          kinks at r=0 (delta=+1) and r=1 (delta=-1)
      vanleer : phi = 0 (r<=0) / 2r/(1+r)      kink at r=0 (delta=+2)
      thr     : phi = clip(delta*(r-r0),0,1)   kinks at r=r0 (delta) and r=r0+1/delta (delta=-delta)
    The kinks of the last one sit at r0>0 and never coincide with "a neighbour denominator is zero"
    (which is unavoidable for the r=0 kink of a ratio-type limiter).
    """


    def __init__(self, name, r0=0.0, delta=1.0):
        self.name = name
        self.r0, self.delta = r0, delta
        if name == "minmod":
            self.kinks = [(0.0, 0.0, 1.0), (1.0, 1.0, 0.0)]
            self.tag = "minmod"
        elif name == "vanleer":
            self.kinks = [(0.0, 0.0, 2.0)]
            self.tag = "vanleer"
        elif name == "thr":
            self.kinks = [(r0, 0.0, delta), (r0 + 1.0 / delta, delta, 0.0)]
            self.tag = f"thr_r{r0:.2f}_d{delta:.0f}"
        else:
            raise ValueError(name)

    def phi(self, r):
        r = np.asarray(r, dtype=float)
        if self.name == "minmod":
            return np.maximum(0.0, np.minimum(1.0, r))
        if self.name == "vanleer":
            rs = np.where(r > 0.0, r, 1.0)
            return np.where(r > 0.0, 2.0 * rs / (1.0 + rs), 0.0)
        return np.clip(self.delta * (r - self.r0), 0.0, 1.0)

    def dphi(self, r):
        r = np.asarray(r, dtype=float)
        if self.name == "minmod":
            return np.where((r > 0.0) & (r < 1.0), 1.0, 0.0)
        if self.name == "vanleer":
            rs = np.where(r > 0.0, r, 1.0)
            return np.where(r > 0.0, 2.0 / (1.0 + rs) ** 2, 0.0)
        return np.where((r > self.r0) & (r < self.r0 + 1.0 / self.delta),
                        self.delta, 0.0)

    def dphi_side(self, r, side):
        r = np.asarray(r, dtype=float)
        out = self.dphi(r).copy()
        for (kap, dl, dr) in self.kinks:
            hit = np.abs(r - kap) < 1e-9
            if np.any(hit):
                out[hit] = dl if side == "-" else dr
        return out
