import numpy as np
import numba as nb

from . import utils as ut

r"""
A module for calculating different operators 
based on a TB-model
"""


@nb.njit
def convoluteWithSpin(HP, sig, relProjs=None):
    r"""
    convolutes the Hamiltonian HP with the Pauli matrix sig
    can take into account only part of projections relProjs
    """
    Nr = HP.shape[0]
    Np = HP.shape[1]
    Np0 = Np//2
    Hp2 = np.zeros((Nr, Np0, Np0), dtype=np.complex128)
    if not relProjs is None:
        Pm = np.zeros((Np0, Np0), dtype=np.complex128)
        for p in relProjs:
            Pm[p,p] = 1.0

    for irv in range(Nr):
        H1 = np.zeros((Np0, Np0), dtype=np.complex128)
        for i in range(Np0):
            for j in range(Np0):
                Ht1 = HP[irv, 2*i:2*i+2, 2*j:2*j+2]
                H1[i,j] =  np.trace(Ht1@sig)
        if not relProjs is None:
            H1 = Pm@H1@Pm
        Hp2[irv] = H1
    return Hp2



@nb.njit
def ConvertSigma(H, s1, s2):
    r"""
    Takes the part of Hamiltonian ~Pauli matrix s1
    and reproduced it with the Pauli matrix s2
    """
    Nr = H.shape[0]
    Np = H.shape[1]
    H1 = convoluteWithSpin(H, s1)
    Hnew = np.zeros((Nr,Np,Np), dtype=np.complex128)
    for irv in range(Nr):
        H2 = np.kron(H1[irv],s2)
        Hnew[irv] = H2
    return Hnew/2



@nb.njit
def TimeRevH(H,rvecs):
    r"""
    calculates time-reversed TB-Hamiltonian
    H[Nr, Np,Np] matrix (Nr - number of r-vectors, Np - number of projections)
    rvecs - r-vectors of the Hamiltonian

    NOTE: it is implied that the strucrture of eigenstates is kron(projections, s)
          so correct operation in the Wannier basis is not guaranteed
    """
    Nr = H.shape[0]
    Nw = H.shape[1]
    Nw0 = Nw//2
    bsy = np.kron(np.eye(Nw0, dtype=np.complex128), ut.sy)
    Hnew = np.zeros((Nr, Nw,Nw), dtype=np.complex128)
    for irv,rv in enumerate(rvecs):
        irv2, ok = ut.FindRv(rvecs, -rv)
        H1 = H[irv2]
        H2 = bsy@np.transpose(H1)@bsy
        Hnew[irv] = H2
    return Hnew



def TRderivsSelf(HP, rvecs, md=ut.ez):
    r"""
    Calculates the derivatives of the Hamiltonain over directions of the magnetization
    - Ferromagnet is presumed!
    - it is presumed that exchange part of the Hamiltonian is ~sigma_m - Pauli matrix in the magnetization direction

    HP - tb-Hamiltonian 
    rvecs - r-vector structure
    md - direction of the magnetization

    Return list in the relative ccordinates [local ex, local ey]
    """
    Nr = HP.shape[0]
    Nw = HP.shape[1]
    
    ex1, ey1, ez1 = ut.makebasis(md)
    sx1 = ex1[0]*ut.sx + ex1[1]*ut.sy + ex1[2]*ut.sz
    sy1 = ey1[0]*ut.sx + ey1[1]*ut.sy + ey1[2]*ut.sz
    sz1 = ez1[0]*ut.sx + ez1[1]*ut.sy + ez1[2]*ut.sz
    
    HPT = TimeRevH(HP,rvecs)
    Hodd = (HP-HPT)/2
    
    Hd1 = ConvertSigma(HP, sz1, sx1)
    Hd2 = ConvertSigma(HP, sz1, sy1)
   
    return Hd1, Hd2



def TRderivs(HP, rvecs, md=ut.ez):
    r"""
    Calculates the derivatives of the Hamiltonain over directions of the magnetization
    - Ferromagnet is presumed!
    - it is presumed that exchange part of the Hamiltonian is ~sigma_m - Pauli matrix in the magnetization direction

    HP - tb-Hamiltonian 
    rvecs - r-vector structure
    md - direction of the magnetization

    return array in cartesian coordinates
    """
    Nr = HP.shape[0]
    Nw = HP.shape[1]
    
    ex1, ey1, ez1 = ut.makebasis(md)
    sx1 = ex1[0]*ut.sx + ex1[1]*ut.sy + ex1[2]*ut.sz
    sy1 = ey1[0]*ut.sx + ey1[1]*ut.sy + ey1[2]*ut.sz
    sz1 = ez1[0]*ut.sx + ez1[1]*ut.sy + ez1[2]*ut.sz
    
    HPT = TimeRevH(HP,rvecs)
    Hodd = (HP-HPT)/2
    
    Hd1 = ConvertSigma(HP, sz1, sx1)
    Hd2 = ConvertSigma(HP, sz1, sy1)

    ADerivs = np.zeros((3, Nr, Nw, Nw), dtype=np.complex128)
    ADerivs[0] = ex1[0]*Hd1 + ey1[0]*Hd2
    ADerivs[1] = ex1[1]*Hd1 + ey1[1]*Hd2
    ADerivs[2] = ex1[2]*Hd1 + ey1[2]*Hd2
    
    return ADerivs


################################################



def VoperatorRCentr(H, centers, Rvects, cell):
    r""" create a velocity operator in r-space 
    presuming that in wannier space r-operator is diagonal 
    and defined by centersxyz-file

    result is in eV*A

    H - tight-binding Hamiltoniam
    centers - centers of wannier functions
    Rvects - array of (float) r-vectors
    cell - unit cell
    """
    Nr = H.shape[0]
    Nw = H.shape[1]
    Vx = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    Vy = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    Vz = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    for irv, rv in enumerate(Rvects):
        R1 = rv[0]*cell[0] + rv[1]*cell[1] + rv[2]*cell[2]
        for iw1 in range(Nw):
            for iw2 in range(Nw):
                h1 = H[irv,iw1,iw2]
                Vx[irv,iw1,iw2] = 1j*h1*(R1[0] + centers[iw1][0] - centers[iw2][0])
                Vy[irv,iw1,iw2] = 1j*h1*(R1[1] + centers[iw1][1] - centers[iw2][1])
                Vz[irv,iw1,iw2] = 1j*h1*(R1[2] + centers[iw1][2] - centers[iw2][2])
    return Vx,Vy,Vz



def VoperatorGroup(H, Rvects, cell):
    r""" create a group velocity operator in r-space 
    (based only on R-vectors uf cells)

    result is in eV*A

    H - tight-binding Hamiltoniam
    Rvects - array of (float) r-vectors
    cell - unit cell
    """
    Nr = H.shape[0]
    Nw = H.shape[1]
    Vx = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    Vy = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    Vz = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    for irv, rv in enumerate(Rvects):
        R1 = rv[0]*cell[0] + rv[1]*cell[1] + rv[2]*cell[2]
        for iw1 in range(Nw):
            for iw2 in range(Nw):
                h1 = H[irv,iw1,iw2]
                Vx[irv,iw1,iw2] = 1j*h1*(R1[0])
                Vy[irv,iw1,iw2] = 1j*h1*(R1[1])
                Vz[irv,iw1,iw2] = 1j*h1*(R1[2])
    return Vx,Vy,Vz





@nb.njit
def kOperator(Or, rvects, deg, kvec, cell):
    """
    Build k-space operator from a real-space one
    Parameters
    ----------
    Or: Real-space operator (nR, num_wann, num_wann)
    rvects: Lattice vectors R (nR, 3)
    deg: Degeneracy factors from wannier90_hr.dat (nR)
    kvec: k-point np.array(3,)
    num_wann : Number of Wannier functions 
    """
    dim = Or.shape[1]
    Ok = np.zeros((dim, dim), dtype=np.complex128)
    nR = len(rvects)
    kvec = kvec.astype(np.float64)
    for i in range(nR):
        #R = rvects[i].astype(np.float64)
        R = rvects[i]
        rvreal = R[0]*cell[0] + R[1]*cell[1]+R[2]*cell[2]
        phase = np.exp(1j * (kvec@rvreal))
        Ok += (Or[i]/deg[i]) * phase
    #pass
    return Ok


def reformatOperator(Op, rvects, Trvects):
    r"""
    Remake operator Op from the set of r-vectors rvects ot the
    set of r-vectors Trvects 
    """
    Nw = Op.shape[1]
    Nrv = len(rvects)
    Nrvt = len(Trvects)
    Op1 = np.zeros((Nrvt,Nw,Nw), dtype = np.complex128)
    for irv, rv in enumerate(rvects):
        irv1, ok = ut.FindRv(Trvects, rv)
        if ok:
            Op1[irv1] += Op[irv]
    return Op


def Hermitize(op, rvecs):
    r"""
    Makes an operator Hermitian by: (O+O^+)/2
    op - operator
    rvecs - r-vectors
    """
    Nr, Nw, _ = op.shape
    op1 = np.zeros((Nr,Nw,Nw), dtype=np.complex128)
    for ir in range(Nr):
        rv = rvecs[ir]
        ir2,ok = ut.FindRv(rvecs, -rv)
        if ok:
            o1 = op[ir]
            o2 = op[ir2]
            o2c = np.conjugate(np.transpose(o2))
            o1s = (o1 + o2c)/2
            o2s = np.conjugate(np.transpose(o1s))
            op1[ir] = o1s
            op1[ir2] = o2s
    return op1


def CheckHermit(op, rvecs):
    r"""
    Checs how close the operator is to being Hermitian
    returns the maximal deviation and r-vector corresponding to this deviation

    op - operator
    rvecs - array of r-vectors
    """
    Nr, Nw, _ = op.shape

    dmax = 0
    rmax = None
    
    for ir in range(Nr):
        rv = rvecs[ir]
        ir2,ok = ut.FindRv(rvecs, -rv)
        if ok:
            o1 = op[ir]
            o2 = op[ir2]
            o2c = np.conjugate(np.transpose(o2))
            dd = (o1 - o2c)
        else:
            dd = o1
        ad = np.max(np.abs(dd))
        if ad>dmax:
            dmax = ad
            rmax = rv
    return dmax, rmax



def MultRoperators(Op1, Op2, rvects1, rvects2=None, 
                    RelRvects1 = None, RelRvects2 = None, 
                 Trvects=None):
    r"""
    calculates the product of two operators in TB-model (in coordinate representation)
    Op1, Op2 - operators
    rvects1, rvects2 - rvectors for the operator (by default they are the same)
    RelRvects1, RelRvects2 - "relevant" vectors for the operators 
                            can be used to facilitate calcultation when large r-vectros yield small contribution
                            by default all r-vectors are relevant
    Trvects - r-vectors of the resulting operator (by default equal to rvects1)
    """
    if rvects2 is None:
        rvects2 = rvects1
    if Trvects is None:
        Trvects = rvects1
    if RelRvects1 is None:
        RelRvects1 = rvects1
    if RelRvects2 is None:
        RelRvects2 = rvects2
    
    Nr1 = len(Trvects)
    Nw = Op1.shape[1]
    Res = np.zeros((Nr1, Nw, Nw), dtype=np.complex128)
    for rv1 in RelRvects1:
        irv1, fou1 = ut.FindRv(rvects1, rv1)
        for rv2 in RelRvects2:
            irv2, fou2 = ut.FindRv(rvects2, rv2)
            rvT = rv1 + rv2
            irvT, fouT = ut.FindRv(Trvects, rvT)
            # if irvT==41:
            #     print(irvT, rv1, rv2)
            all_ok = fou1 and fou2 and fouT
            if all_ok:
                o1 = Op1[irv1]
                o2 = Op2[irv2]
                Res[irvT] += o1@o2
    return Res



def dToperatorR(oR, H, rvects, relRrvects=None):
    r"""
    calculation of a time-derivative of an operator oR
    by the expression 1j*(H*oR - oR*H)  
    (\hbar=1 in all the code)
    rvects - r-vectors of Hamiltonian/operator

    relRrvects - relevant r-vectors of the operator (all by default)
    """
    if relRrvects is None:
        relRrvects = rvects
    T1 = MultRoperators(H, oR, rvects, RelRvects2 = relRrvects)
    T2 = MultRoperators(oR, H, rvects, RelRvects1 = relRrvects)
    res = 1j*(T1-T2)
    return res



