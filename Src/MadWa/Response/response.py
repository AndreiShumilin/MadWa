import numpy as np
import numba as nb
import scipy as sp


r"""
Module controlse the calculation of the responce functions 
without in-scattering (vertex terms in diagram techniques)
"""

from .kernels import *
from ..Tbasic import tbroutines as tbroutines
from ..Utils import TBoperators as oper


@nb.njit
def Responce(H, Op1, OpV, rvecs, deg, cell,
             kpts, weights, 
             KernelRe, KernelIm, 
             Ef,
             Gamma=0.01):
    r"""
    Responce of operator based on analytically integrated Kernels
    """
    Nk = len(kpts)
    Nr = H.shape[0]
    Nw = H.shape[1]
    RmapR = np.zeros(Nk)
    RmapI = np.zeros(Nk)
    RR = 0
    RI = 0
    for ik,kv in enumerate(kpts):
        # if ik %100==0:
        #     print(ik,kv)
        w = weights[ik]
        Hk = tbroutines.Hk_njit(H, rvecs, deg, kv, cell)
        O1k = oper.kOperator(Op1, rvecs, deg, kv, cell)
        Ovk = oper.kOperator(OpV, rvecs, deg, kv, cell)
        #OO = O1k@Ovk
        eig,evec = np.linalg.eigh(Hk)
        for iw1 in range(Nw):
            for iw2 in range(Nw):
                e1 = eig[iw1]
                e2 = eig[iw2]
                psi1 = evec[...,iw1]
                psi2 = evec[...,iw2]
                # print(e1,e2,Ef,Gamma)
                respR = KernelRe(e1,e2,Ef,Gamma)
                respI = KernelIm(e1,e2,Ef,Gamma)
                # print(respR, respI)
                # print('------------')
                #el = np.conjugate(psi1)@OO@psi2
                el = (np.conjugate(psi1)@O1k@psi2) * (np.conjugate(psi2)@Ovk@psi1)
                elRe = np.real(el)
                elIm = np.imag(el)
                RmapR[ik] += elRe*respR
                RmapI[ik] += elIm*respI
                RR += elRe*respR*w
                RI += elIm*respI*w
    return RR, RI, RmapR, RmapI



@nb.njit
def ResponceK(Hk, O1k, Ovk, 
             k, 
             KernelRe, KernelIm, 
             Ef,
             Gamma=0.01, w=1):
    r"""
    Responce of operator based on analytically integrated Kernels
    at a single k-vector
    """
    Nw = Hk.shape[0]
    RR = 0
    RI = 0

    #OO = O1k@Ovk
    eig,evec = np.linalg.eigh(Hk)
    for iw1 in range(Nw):
        for iw2 in range(Nw):
            e1 = eig[iw1]
            e2 = eig[iw2]
            psi1 = evec[...,iw1]
            psi2 = evec[...,iw2]
            # print(e1,e2,Ef,Gamma)
            respR = KernelRe(e1,e2,Ef,Gamma)
            respI = KernelIm(e1,e2,Ef,Gamma)
            # print(respR, respI)
            # print('------------')
            el = (np.conjugate(psi1)@O1k@psi2) * (np.conjugate(psi2)@Ovk@psi1)
            elRe = np.real(el)
            elIm = np.imag(el)
            RR += elRe*respR*w
            RI += elIm*respI*w
    return RR, RI

