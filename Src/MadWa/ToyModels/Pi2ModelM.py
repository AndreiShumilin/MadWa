import numpy as np
import numba as nb

from ..Tbasic import tbasic 
from ..Tbasic import tbroutines
from ..Utils import utils as ut

r"""
A simplified model of p-states, featuring only px and py
"""

s0 = np.array(((1,0),(0,1)), dtype=np.complex128)
sx = np.array(((0,1),(1,0)), dtype=np.complex128)
sy = np.array(((0,-1j),(1j,0)), dtype=np.complex128)
sz = np.array(((1,0),(0,-1)), dtype=np.complex128)


spup = np.array([(1,0),(0,0)], dtype = np.complex128)
spdown = np.array([(0,0),(0,1)], dtype = np.complex128)


class PiModel2D:
    r"""
    a simple 2D TB-model with two p-states (px and py)
    Used as a test for damping part
    
    ts, tp --- sigma- and pi-bonds respectively
    a - size of the cell
    kap - spin-orbit coupling

    kapR - Rashba spin-orbit terms in sigma-hoppings (combines SOC and broken mirror)
    tM - "magnetic" mart of the hopping (sigma-term) (will provide TF-odd velocity)
    """

    def __init__(self,ts=1, tp=0.0,a=1,kap=0.1, b=0.3, by=None,
                kapR = 0.0, tm = 0.0):
        self.ts = ts
        self.tp = tp
        self.tm = tm
        self.a = a
        self.kap = kap
        self.kapR = kapR
        self.bx = b
        self.cell = np.diag((a,a,a))
        if by is None:
            self.by = b
        else: 
            self.by = by
        self.rvecs = np.array([(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)])
        self.Nrv = 5
        self.Nw = 2*2

        self.bb = np.diag((self.bx, self.by))
        
        self.atoms = [('At', np.zeros(3)),]
        self.proj = None

        
    def generateTB(self, m):
        sm = m[0]*ut.sx + m[1]*ut.sy + m[2]*ut.sz

        Hij  = np.zeros((self.Nrv, self.Nw, self.Nw), dtype=np.complex128)
        Hij[0] += np.kron(self.bb, sm)
        Hij[0] += self.kap*np.kron(ut.sy, ut.sz)
        
        ## 0->+x, rv=1
        irv = 1
        tr = np.diag((1,0))
        tr2 = np.diag((0,1))
        tmat = self.ts* np.cos(self.kapR)*np.kron(tr, ut.s0) 
        tmat += self.ts*(-1j)*np.sin(self.kapR)*np.kron(tr, ut.sy) 
        tmat += self.tm*np.kron(tr,sm) 
        tmat += self.tp*np.kron(tr2, ut.s0)
        Hij[irv] += tmat

        ## -x<-0, rv=2
        irv = 2
        tr = np.diag((1,0))
        tr2 = np.diag((0,1))
        tmat = self.ts* np.cos(self.kapR)*np.kron(tr, ut.s0) 
        tmat += self.ts*(1j)*np.sin(self.kapR)*np.kron(tr, ut.sy) 
        tmat += self.tm*np.kron(tr,sm) 
        tmat += self.tp*np.kron(tr2, ut.s0)
        Hij[irv] += tmat

        ## 0->+y, rv=3
        irv = 3
        tr = np.diag((0,1))
        tr2 = np.diag((1,0))
        tmat = self.ts* np.cos(self.kapR)*np.kron(tr, ut.s0) 
        tmat += self.ts*(1j)*np.sin(self.kapR)*np.kron(tr, ut.sx) 
        tmat += self.tm*np.kron(tr,sm) 
        tmat += self.tp*np.kron(tr2, ut.s0)
        Hij[irv] += tmat

        ## -y<-0, rv=4
        irv = 4
        tr = np.diag((0,1))
        tr2 = np.diag((1,0))
        tmat = self.ts* np.cos(self.kapR)*np.kron(tr, ut.s0) 
        tmat += self.ts*(-1j)*np.sin(self.kapR)*np.kron(tr, ut.sx) 
        tmat += self.tm*np.kron(tr,sm) 
        tmat += self.tp*np.kron(tr2, ut.s0)
        Hij[irv] += tmat

        TB = tbasic.TBasic()
        TB.manual(Hij, self.rvecs, cell=self.cell)
        W = np.zeros((self.Nrv, self.Nw, self.Nw), dtype=np.complex128)
        W[0] += np.eye(4)
        TB.manualProjections(self.atoms, self.proj, W)
        TB.centers=np.zeros((self.Nw,3))
        TB.Roper_fromCen()
        TB.calculate_V_from_R()
        return TB


