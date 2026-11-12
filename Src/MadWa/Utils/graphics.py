import matplotlib.pyplot as plt
import matplotlib.pylab as pl
import numpy as np

from . import utils as ut


def curveLine(p0, p1, crv, Np=30):
    len1 = np.linalg.norm( p1 - p0 )
    tt = np.linspace(0,1,Np)

    vmove = p1 - p0
    ez = np.array((0,0,1), dtype=np.float64)
    shftV = np.cross(ez,vmove)*crv
    
    xl = []
    yl = []
    for t in tt:
        p = p0*(1-t) + t*p1
        pSh = p + shftV*t*(1-t)
        xl.append(pSh[0])
        yl.append(pSh[1])
    xar = np.array(xl)
    yar = np.array(yl)
    return xar, yar

def Draw2DCell(cell, linewidth=0.5):
    xx1 = [0, cell[0,0]]
    yy1 = [0, cell[0,1]]
    plt.plot(xx1,yy1, 'k-', linewidth=linewidth)
    xx1 = [cell[0,0], cell[0,0]+cell[1,0]]
    yy1 = [cell[0,1], cell[0,1]+cell[1,1]]
    plt.plot(xx1,yy1, 'k-', linewidth=linewidth)
    xx1 = [cell[0,0]+cell[1,0], cell[1,0]]
    yy1 = [cell[0,1]+cell[1,1], cell[1,1]]
    plt.plot(xx1,yy1, 'k-', linewidth=linewidth)
    xx1 = [cell[1,0],0]
    yy1 = [cell[1,1],0]
    plt.plot(xx1,yy1, 'k-', linewidth=linewidth)


def DrawTBHam2D(rvecs, Htb, cen, cell=np.eye(3), MaxNx = 10000, MaxNy=10000, curMax=0.3, 
                cmapS=pl.cm.viridis, cmapLn=pl.cm.bwr, absMax=0.01, fileF=None, AtCoords=None, AtSize=10,
               PlotCell=True):
    Nrv = rvecs.shape[0]
    Nw = Htb.shape[1]

    i0 = -1
    for irv,rv in enumerate(rvecs):
        if ((rv[0]==0) and (rv[1]==0) and (rv[2]==0) ):
            #print(rv, irv)
            i0 = irv
    if i0<0:
        print('Pozor: no zero r-vector!')
        return None
    #print(i0, rvecs[i0])

    H0 = Htb[i0]
    Ens = np.real(np.diagonal(H0))
    Emax = np.max(Ens)
    Emin = np.min(Ens)
    #print(Emin, Emax)

    H0nd = H0.copy()
    for i in range(Nw):
        H0nd[i,i]=0.0
    HElMax = np.max(np.abs(H0nd))
    #print(HElMax)

    plt.figure(figsize=(15,15))

    if PlotCell:
        Draw2DCell(cell)
    
    for irv,rv in enumerate(rvecs):
        if np.abs(rv[0]) < MaxNx:
            if np.abs(rv[1]) < MaxNy:
                for iw in range(Nw):
                    r1 = cen[iw] + rv[0]*cell[0] + rv[1]*cell[1]
                    colN = 2*(Ens[iw] - Emin)/(Emax-Emin) -1
                    col1 = cmapS(colN)
                    plt.plot((r1[0],),(r1[1],), 'o', color=col1)

    for irv,rv in enumerate(rvecs):
        if np.abs(rv[0]) < MaxNx:
            if np.abs(rv[1]) < MaxNy:
                for iw1 in range(Nw):
                    for iw2 in range(Nw):
                        p0 = cen[iw1]*np.array((1.0,1.0,0.0))
                        p1 = (cen[iw2]  + rv[0]*cell[0] + rv[1]*cell[1]  )*np.array((1.0,1.0,0.0))
                        Hel = Htb[irv,iw1,iw2]
                        if np.abs(Hel)/HElMax > absMax:
    
                            crv = (1 - np.abs(Hel)/HElMax)*curMax
                            crv * np.sign(np.real(Hel))
                            #crv = 0.1
                            xx1, yy1 = curveLine(p0, p1, crv)
    
                            colN = np.abs(Hel)/HElMax*np.sign(np.real(Hel))
                            
                            col2 = cmapLn(colN)
                            
                            plt.plot(xx1,yy1,'-', color=col2, linewidth=0.5)


                           
    if not AtCoords is None:
        for atc in AtCoords:
            xl = (atc[0],)
            yl = (atc[1],)
            plt.plot(xl,yl,'bx',markersize=AtSize)
        
    if not fileF is None:
        plt.savefig(fileF, bbox_inches='tight')
    plt.show()

######0000000000000000000000000000000000000000000000000000
###3 second version of DrawHam



def drawCellLine(rv0, rv1, ex1,ey1, lw=0.5):
    xx = [rv0@ex1, rv1@ex1]
    yy = [rv0@ey1, rv1@ey1]
    plt.plot(xx, yy, 'k-', linewidth=lw)

def drawCell1(cell, ex1,ey1, lw=0.5):
    zer = np.zeros(3)
    a1 = cell[0]
    a2 = cell[1]
    a3 = cell[2]
    fin = a1 + a2 + a3
    for iv1,v1 in enumerate([zer, a1, a2, a3]):
        for iv2,v2 in enumerate([zer, a1, a2, a3]):
            if (iv2!=0) and (iv1!=iv2):
                drawCellLine(v1, v1+v2, ex1,ey1, lw=lw)
                drawCellLine(fin-v1, fin-v1-v2, ex1,ey1, lw=lw)

def drawHam2(TB, rvs, ex1, ey1, absMax=1.0, curMax=2.0, wans1=None, wans2=None,
            cmapS=pl.cm.viridis, cmapLn=pl.cm.bwr, zShift_cell=False):
    plt.figure(figsize=(15,15))
    drawCell1(TB.cell, ex1,ey1, lw=0.5)
    cen = TB.centers
    cell = TB.cell
    if wans1 is None:
        wans1 = [i for i in range(TB.num_wann)]
    if wans2 is None:
        wans2 = wans1

    H0 = TB.H_ij[TB.iZeroR]
    Ens = np.real(np.diagonal(H0))
    Emax = np.max(Ens)
    Emin = np.min(Ens)
    Nw = TB.num_wann

    H0nd = H0.copy()
    for i in range(Nw):
        H0nd[i,i]=0.0
    HElMax = np.max(np.abs(H0nd))

    for rv in rvs:
        for iw in range(Nw):
            r1 = cen[iw] + rv[0]*cell[0] + rv[1]*cell[1] + rv[2]*cell[2]

            if zShift_cell and r1[2]<0:
                r1 += TB.cell[2]
            
            colN = 2*(Ens[iw] - Emin)/(Emax-Emin) -1
            col1 = cmapS(colN)
            plt.plot((r1@ex1,),(r1@ey1,), 'o', color=col1)

    for rv in rvs:
        irv, ok = ut.FindRv(TB.Irvects, np.asarray(rv) )
        for iw1 in wans1:
            for iw2 in wans2:
                p03d = cen[iw1]
                if zShift_cell and p03d[2]<0:
                    p03d += TB.cell[2]
                
                p13d = (cen[iw2]  + rv[0]*cell[0] + rv[1]*cell[1]  + rv[2]*cell[2] )
                if zShift_cell and p13d[2]<0:
                    p13d += TB.cell[2]
                p0 = np.array((p03d@ex1, p03d@ey1,0))
                p1 = np.array((p13d@ex1, p13d@ey1,0))


                Hel = TB.H_ij[irv,iw1,iw2]

                if np.abs(Hel) > absMax:

                    crv = (1 - np.abs(Hel)/HElMax)*curMax
                    crv * np.sign(np.real(Hel))
                    #crv = 0.1
                    xx1, yy1 = curveLine(p0, p1, crv)

                    colN = np.abs(Hel)/HElMax*np.sign(np.real(Hel))
                    
                    col2 = cmapLn(colN)
                    
                    plt.plot(xx1,yy1,'-', color=col2, linewidth=0.5)
    




