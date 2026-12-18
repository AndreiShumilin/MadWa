import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pylab as pl



from ..Utils.utils import ex,ey,ez
from ..Utils import utils as ut
from ..Utils import TBoperators as oper


r"""
  The module to analise the projections of w90
  andprojecting Hamiltonian to subspaces
"""







def Proj_numbers(info, Sy=None, tl=None, tm=None, zrange=None, spin=None):
    r"""
    selects the numbers of projections based on some criteia:
    Sy - symbol of the atom
    tl - l-value (0=s, 1=p, 2=d)
    tm - m-value (according to W90 documentation)
    zrange = (z1, z2) range in z-coordinate
    spin - spin +1 or -1 (relevant for systems with SOC)
    """
    nn = []
    for n, item in enumerate(info):
        good = True
        
        if (not (Sy is None)):
            Sy1 = item['atom']
            if (Sy1 != Sy):
                good = False
        if (not (tl is None)) and (tl != item['l']):
            good = False
        if (not (tm is None)) and (tm != item['mr']):
            good = False
        if (not (zrange is None)):
            zcoo = item['center'][2]
            if not((zcoo>zrange[0]) and (zcoo<zrange[1])):
                good = False
        if not(spin is None):
            sp = item['spin']
            if sp != spin:
                good = False
        if good:
            nn.append(n)
    return nn

def Wlis2vec(TB, listWan):
    r"""
    converts set of projection to the vector of 1 or 0
    1 - projection included
    0 - not included
    """
    vec1 = np.zeros(TB.num_wann)
    for n in listWan:
        vec1[n] = 1
    return vec1


def weiE(TB, k, vecWan):
    r"""
    calculates eigenstates and the weights of each wavefunction at a given k-point (k)
    based on a vector of relevant projectios (vecWan)
    TB - tight-binding model

    !!! The procedure targets the situation when 1-1 relation between wannier functions and projections is possible
    (used in weiSpectrum)
    """
    Hk = TB.get_Hk(k)
    Nw = TB.num_wann
    eig, evec = np.linalg.eigh(Hk)
    wei = np.zeros(Nw)
    for ib in range(Nw):
        psi =  evec[...,ib]
        w1 = np.sum(np.abs( (psi*vecWan)*(psi*vecWan) ))
        wei[ib] = w1
    return eig, wei


def convoluteE(TB, k, oper, wtype='Re'):
    r"""
    calculates weighted energies based on the convolutionwith an operator oper
    
    TB - tight-binding model
    k = k-point
    operator to convolute

    !!! The procedure targets the situation when 1-1 relation between wannier functions and projections is possible
    (used in weiSpectrum)
    """
    Hk = TB.get_Hk(k)
    Nw = TB.num_wann
    eig, evec = np.linalg.eigh(Hk)
    wei = np.zeros(Nw)
    for ib in range(Nw):
        psi =  evec[...,ib]
        w0 = np.conjugate(psi)@oper@psi
        if wtype == 'Re':
            w1 = np.real(w0)
        elif wtype == 'Im':
            w1 = np.imag(w0)
        else:
            w1 = np.abs(w0)
        wei[ib] = w1
    return eig, wei


def spinSpectrum(TB, kk, sdir=ut.ez):
    sig = sdir[0]*ut.sx + sdir[1]*ut.sy + sdir[2]*ut.sz
    Nw = TB.num_wann
    Nw0 = Nw//2
    ones = np.eye(Nw0)
    soper = np.kron(ones,sig)
    Nk = len(kk)
    ens = np.zeros((Nk, TB.num_wann))
    spins = np.zeros((Nk, TB.num_wann))
    for ik,k in enumerate(kk):
        eig1, sp1 = convoluteE(TB, k, soper)
        ens[ik] = eig1
        spins[ik] = sp1
    return ens, spins


def weiSpectrum(TB, kk, listWan):
    r"""
    calculated the spectrum at the set of k-points kk
    with the weights based on a list of relevant Wannier functions listWan

    !!! The procedure targets the situation when 1-1 relation between wannier functions and projections is possible
    """
    vecWan = Wlis2vec(TB, listWan)
    Nk = len(kk)
    ens = np.zeros((Nk, TB.num_wann))
    wei = np.zeros((Nk, TB.num_wann))
    for ik,k in enumerate(kk):
        eig1, wei1 = weiE(TB, k, vecWan)
        ens[ik] = eig1
        wei[ik] = wei1
    return ens, wei



def selectWF(TB, k, Erange, projset, Pmin=0.3, fulloutput=False):
    projvec = Wlis2vec(TB, projset) 
    ens, wei = weiE(TB, k, projvec)
    Nw = len(ens)
    psiset = []
    for iw in range(Nw):
        if (ens[iw]>Erange[0]) and (ens[iw]<Erange[1]) and (wei[iw]>Pmin):
            psiset.append(iw)
    if fulloutput:
        ensRed = np.array([ens[i] for i in psiset])
        return psiset, ens, ensRed, wei
    else:
        return psiset      


def projectOperatorR(TB, OpR, k, bandSet):
    r"""
    projects operator OrP (in r-representation corresponding to TB) to the set of wavefunctions bandSet ant the k-point k
    """
    Hk = TB.get_Hk(k)
    OpK = oper.kOperator(OpR, TB.Irvects, TB.deg, k, TB.cell)

    N1 = len(bandSet)
    eig1, evec1 = np.linalg.eigh(Hk)
    psiset = [evec1[...,ib] for ib in bandSet]
    Ored = np.zeros((N1,N1), dtype=np.complex128)
    for ip1 in range(N1):
        for ip2 in range(N1):
            psi1c = np.conjugate(psiset[ip1])
            psi2 = psiset[ip2]
            term = psi1c@(OpK@psi2)
            Ored[ip1,ip2] = term
    return Ored 



############################### plotting ######################################################################


def getColors(wei, cmap=pl.cm.GnBu):
    return [cmap(w) for w in wei]

def scatterbands(ens, wei, KData, s=1, cmap=pl.cm.GnBu, wmin=0.1, wmax=1):
    r"""
    makes a scatterplot for bands basing on the provided weights wei - typically, projectability on some subspace
    
    ens - energies [Nkpt x Nb] array
    wei - weights [Nkpt x Nb] array; expected to be positive
    KData - data on the k-points; [xx, kpoi, Xmarks, Labels], 
                                    as generated by ut.get_kpath + Labels for x-axis
    s - size of the dot
    cmap - colormap
    wmin - minimal weight. values below wmin are treated as zeor
    wmax - maximal weight (for colors)
    """
    Nk, Nb = ens.shape
    xx, kpoi, Xmarks, Labels = KData
    
    for ib in range(Nb):
        pas1 = wei[...,ib] > wmin
        cols1 = getColors(wei[...,ib]*pas1/wmax, cmap=cmap)
        plt.scatter(xx, ens[...,ib], s=s, c=cols1)



def scatterbandsSpin(ens, vals, KData, s=1, cmap=pl.cm.bwr, vmin=-1, vmax=1, bmin=None, bmax=None):
    r"""
    makes a scatterplot for bands basing on the provided values (vals) expected to be both negative and positive
    typically used for spin projections
    ens - energies [Nkpt x Nb] array
    vals - values [Nkpt x Nb] array
    KData - data on the k-points; [xx, kpoi, Xmarks, Labels], 
                                    as generated by ut.get_kpath + Labels for x-axis
    s - size of the dot
    cmap - colormap
    vmin, vmax - minimum and maximum for the values
    bmin, bmax - band indieces, allow to make a plot only for bands b with bmin < b < bmax
    """
    Nk, Nb = ens.shape
    xx, kpoi, Xmarks, Labels = KData

    if bmin is None:
        bmin = 0
    if bmax is None:
        bmax = Nb
    
    for ib in range(bmin,bmax):
        cols1 = getColors((vals[...,ib] - vmin)/(vmax - vmin), cmap=cmap)
        plt.scatter(xx, ens[...,ib], s=s, c=cols1)




############################### reading projection info #######################################################

def projections_from_out(fname,  Atoms, cell, prec=3e-2, SOC=False):
    r"""
    gets detailed information on the projection from wannier.out file

    fname - name of seedname.wout file
    Atomes - list of [('Symbol', position),...] describing the atoms
    cell - unit cell
    prec - precision to find the atom
    SOC - whethere we expect SOC to be included
    """
    def extract_wannier_projections_out(filename):
        with open(filename, 'r') as f:
            lines = f.readlines()
        proj_index = next((i for i, line in enumerate(lines) if "PROJECTIONS" in line.upper()), None)
        if proj_index is None:
            print("PROJECTIONS section not found.")
            return None
        border1_index = next((j for j in range(proj_index, len(lines)) if lines[j].strip().startswith("+")), None)
        if border1_index is None:
            print("First border line not found after PROJECTIONS.")
            return None
        header_index = border1_index + 1
        border2_index = header_index + 1
        if border2_index >= len(lines) or not lines[border2_index].strip().startswith("+"):
            print("Second border (after header) not found.")
            return None
        start_data = border2_index + 1
        end_data = next((k for k in range(start_data, len(lines)) if lines[k].strip().startswith("+")), len(lines))
        data_lines = [
            line.strip().strip("|").strip()
            for line in lines[start_data:end_data]
            if line.strip() and line.strip().startswith("|")
        ]
        return data_lines

    dlines = extract_wannier_projections_out(fname)
    if dlines is None:
        return None
    if len(dlines) == 0:
        return None
    projections = []
    for iln,lin in enumerate(dlines):
        prj = {}
        data = lin.split()
        centerA = float(data[0])*cell[0] + float(data[1])*cell[1] + float(data[2])*cell[2]
        rco = np.array(( float(data[0]),float(data[1]), float(data[2]) ))
        sy, found = ut.findAtomSymb(rco, Atoms, cell, prec=3e-2)
        if found:
            prj['atom'] = sy
        else:
            prj['atom'] = 'At'
        prj['center'] = centerA
        prj['l'] = int(data[3])
        prj['mr'] = int(data[4])
        prj['r'] = int(data[5])
        prj['z-axis'] = np.array([float(data[6]), float(data[7]), float(data[8])])
        prj['x-axis'] = np.array([float(data[9]), float(data[10]), float(data[11])])
        prj['zona'] = float(data[12])
        if SOC:
            if iln%2 ==0:
                prj['spin'] = 1
            else:
                prj['spin'] = -1
        projections.append(prj)
    return projections
