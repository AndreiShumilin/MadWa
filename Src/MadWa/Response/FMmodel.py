import numpy as np
import numba as nb
import scipy as sp

import os

from scipy.spatial.transform import Rotation

from MadWa.Tbasic import tbroutines as tbroutines
from MadWa.Tbasic import Wann2Proj as w2p
from MadWa.Utils import TBoperators as oper
from MadWa.Utils import utils as ut
from MadWa.Utils import Log as logs
from . import response as resp

import MadWa.Analysis.ProjAnalysis as prj

@nb.njit
def ProjectedHodd(Hodd_r, S_r, kvec, rvects, deg, cell):
    r"""
    Ensures that odd-Hamiltonian does not have non-diagonal terms in spin S_r
    (S_r normally should corresponds to magnetization direction)

    Hodd_r - TR-odd part of the Hamiltonian in r-space
    kvec - k-vector
    rvects,deg,cell - as in any transfornation to k-space
    """
    Hk = oper.kOperator(Hodd_r, rvects, deg, kvec, cell)
    Sk = oper.kOperator(S_r, rvects, deg, kvec, cell)
    
    Nw = Hk.shape[0]
    Pp = np.zeros((Nw,Nw), dtype=np.complex128)
    Pm = np.zeros((Nw,Nw), dtype=np.complex128)
    eig, evec = np.linalg.eigh(Sk)
    for iw in range(Nw):
        psi = evec[...,iw]
        psic = np.conjugate(psi)
        if eig[iw]>0:
            Pp += ut.vecKron(psi,psic) 
        elif eig[iw]<0:
            Pm += ut.vecKron(psi,psic) 
    return Pp@Hk@Pp + Pm@Hk@Pm


@nb.njit
def Toperator(Hodd_r, Sm_r, Sa_r, kvec, rvects, deg, cell):
    Hprj = ProjectedHodd(Hodd_r, Sm_r, kvec, rvects, deg, cell)
    Sa_k = oper.kOperator(Sa_r, rvects, deg, kvec, cell)
    To = 1j*(Hprj@Sa_k - Sa_k@Hprj)
    return To



@nb.njit
def ResponceTorqueFMproj(H, Hodd, Sm, Sa, OpV, rvecs, deg, cell,
             kpts, weights, 
             KernelRe, KernelIm, 
             Ef,
             Gamma=0.01):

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
        OTk = Toperator(Hodd, Sm, Sa, kv, rvecs, deg, cell)
        Ovk = oper.kOperator(OpV, rvecs, deg, kv, cell)
        rr1 ,ri1 = resp.ResponceK(Hk, OTk, Ovk, kv, KernelRe, KernelIm, 
             Ef, Gamma=Gamma)
        RmapR[ik] += rr1
        RmapI[ik] += ri1
        RR += rr1*w
        RI += ri1*w
    return RR, RI, RmapR, RmapI



@nb.njit
def EquilibriumTorqueFMproj(H, Hodd, Sm, Sa, rvecs, deg, cell,
             kpts, weights, 
             Ef,
             Gamma=0.01):

    Nk = len(kpts)
    Nr = H.shape[0]
    Nw = H.shape[1]
    Rmap = np.zeros(Nk)
    R = 0
    for ik,kv in enumerate(kpts):
        w = weights[ik]
        Hk = tbroutines.Hk_njit(H, rvecs, deg, kv, cell)
        OTk = Toperator(Hodd, Sm, Sa, kv, rvecs, deg, cell)
        ei, evec = np.linalg.eigh(Hk)
        for iw in range(Nw):
            if ei[iw] < Ef:
                psi=evec[...,iw]
                T1 = np.conjugate(psi)@OTk@psi
                Rmap[ik] += np.real(T1)
                R += T1*w
    return R, Rmap


class FMmodel:
    def __init__(self,TB, Ef, KGrid, ez=ut.ez,
                 RelRvects=None, RelDisRvects = None, Auto_full=False,
                 name=None, Gamma=0.01, fileDir=None,
                 Resolved = False,  resolvePrj=None):
        r"""
        Main class to calculate torques for ferromagnetic (1 sublattice) TB-models

        Resolved: True means that the calculations will be atom-resolved requires resolvePrj
        resolvePrj: set of lists of projections. Each corresponds to a single atom (or something that should be resolved)
                    example: [(1,2,3), (4,5,6), (7,8,9)]
                    
        """
        self.TB0 = TB
        self.ez = ez
        self.rvecs = self.TB0.Irvects
        self.deg = TB.deg
        self.Nr = len(self.rvecs)
        self.irv0 = TB.iZeroR
        self.Nw = self.TB0.num_wann
        self.Nw0 = self.Nw//2
        self.W = self.TB0.W
        self.cell = TB.cell
        self.X, self.Y, self.Z = TB.X_ij, TB.Y_ij, TB.Z_ij
        if fileDir is None:
            self.fileDir = ''
        else:
            if not os.path.exists(fileDir):
                os.mkdir(fileDir)
            self.fileDir = fileDir
        self.name = name

        if name is None:
            self.log = logs.Log(notExist=True)
        else:
            self.Logfile = os.path.join(self.fileDir, self.name + '.log')
            self.log = logs.Log(fname=self.Logfile)

        self.Ef = Ef
        self.Gamma = Gamma
        self.KGrid = KGrid
        
        self.H0 = self.TB0.H_ij
        self.H_TR = oper.TimeRevH(self.H0, self.rvecs) 
        self.Heven = (self.H0 + self.H_TR)/2
        self.Hodd = (self.H0 - self.H_TR)/2

        oneI = np.eye(self.Nw0)
        self.oneI = oneI
        Sx_p = np.kron(oneI, ut.sx)
        Sy_p = np.kron(oneI, ut.sy)
        Sz_p = np.kron(oneI, ut.sz)
        self.Sp = np.array([Sx_p, Sy_p, Sz_p])
        Sp_rvecs = np.array([(0,0,0),])
        Sx_pA = np.array([Sx_p,])
        Sy_pA = np.array([Sy_p,])
        Sz_pA = np.array([Sz_p,])
        Sx_w = w2p.PtoWann(Sx_pA, Sp_rvecs, self.W, self.rvecs, 
             RelRvects=RelRvects, RelDisRvects = RelDisRvects, Auto_full=Auto_full)
        Sy_w = w2p.PtoWann(Sy_pA, Sp_rvecs, self.W, self.rvecs, 
             RelRvects=RelRvects, RelDisRvects = RelDisRvects, Auto_full=Auto_full)
        Sz_w = w2p.PtoWann(Sz_pA, Sp_rvecs, self.W, self.rvecs, 
             RelRvects=RelRvects, RelDisRvects = RelDisRvects, Auto_full=Auto_full)
        self.Sw = np.array([Sx_w, Sy_w, Sz_w]) 

        self.Resolved = Resolved
        self.resolvePrj = resolvePrj
        self.Nprj = 0
        if self.Resolved:
            self.Nprj = len(self.resolvePrj)
            self.Sp_prj = []
            self.Sw_prj = []
            for i in range(self.Nprj):
                pvec= prj.Wlis2vec(self.TB0, self.resolvePrj[i])
                pmat = np.diag(pvec)
                #-----
                Sx_p1 = pmat@Sx_p@pmat
                Sy_p1 = pmat@Sy_p@pmat
                Sz_p1 = pmat@Sz_p@pmat
                Sp1 = np.array([Sx_p1, Sy_p1, Sz_p1])
                self.Sp_prj.append(Sp1)
                #-----
                Sx_pA1 = np.array([Sx_p1,])
                Sy_pA1 = np.array([Sy_p1,])
                Sz_pA1 = np.array([Sz_p1,])
                Sx_w1 = w2p.PtoWann(Sx_pA1, Sp_rvecs, self.W, self.rvecs, 
                     RelRvects=RelRvects, RelDisRvects = RelDisRvects, Auto_full=Auto_full)
                Sy_w1 = w2p.PtoWann(Sy_pA1, Sp_rvecs, self.W, self.rvecs, 
                     RelRvects=RelRvects, RelDisRvects = RelDisRvects, Auto_full=Auto_full)
                Sz_w1 = w2p.PtoWann(Sz_pA1, Sp_rvecs, self.W, self.rvecs, 
                     RelRvects=RelRvects, RelDisRvects = RelDisRvects, Auto_full=Auto_full)
                Sw1 = np.array([Sx_w1, Sy_w1, Sz_w1]) 
                self.Sw_prj.append(Sw1)
            self.Sw_outer = self.Sw.copy()    ### part of the spin operators that is outside of the selected projections
            for i in range(self.Nprj):
                self.Sw_outer -= self.Sw_prj[i]

        self.init_c = False
        s1 = 'Resopnce in a TB model of ferromagnet, name = '+str(self.name)
        self.log.Twrite2(s1)
        self.log.cut()

    def generateSw(self,m, nproj=None):
        r"""
        generates wannier-basis spin operator
        m - direction

        nproj - number of projection (for Resolved calculation)
            None : complete operator
            nproj >= 0 : some projection
            nproj < 0 : "outside of all projections" part
        """
        if nproj is None:
            return self.Sw[0]*m[0] + self.Sw[1]*m[1] + self.Sw[2]*m[2]
        elif nproj >= 0:
            return self.Sw_prj[nproj][0]*m[0] + self.Sw_prj[nproj][1]*m[1] + self.Sw_prj[nproj][2]*m[2]
        else:
            return self.Sw_outer[0]*m[0] + self.Sw_outer[1]*m[1] + self.Sw_outer[2]*m[2] 

    def rotatedOper(self, Op, m):
        Rot = Rotation.align_vectors(m, ut.ez)[0]
        rv = Rot.as_rotvec()
        teta = np.linalg.norm(rv)
        teta2 = teta/2
        if teta<ut.gen_zero:
            return self.Hodd.copy()
        nv = rv/np.linalg.norm(rv)
        sigma_n = nv[0]*ut.sx + nv[1]*ut.sy + nv[2]*ut.sz

        U = np.cos(teta2)*np.kron(self.oneI, ut.s0) - 1j*np.sin(teta2)*np.kron(self.oneI, sigma_n)
        Uc = np.conjugate(np.transpose(U))

        Orot = np.zeros((self.Nr, self.Nw, self.Nw), dtype=np.complex128)
        for irv in range(self.Nr):
            O0 = Op[irv]
            O1 = U@O0@Uc
            Orot[irv] = O1
        return Orot

    def rotatedHV(self,m):
        HOrot = self.rotatedOper(self.Hodd, m)
        Hrot = self.Heven + HOrot

        Vgx,Vgy,Vgz = oper.VoperatorGroup(Hrot, self.rvecs, self.cell)
        Vax = oper.dToperatorR(self.X, Hrot, self.rvecs)
        Vay = oper.dToperatorR(self.Y, Hrot, self.rvecs)
        Vaz = oper.dToperatorR(self.Z, Hrot, self.rvecs)

        Vx = Vgx + Vax
        Vy = Vgy + Vay
        Vz = Vgz + Vaz
        
        return Hrot,HOrot, (Vx, Vy, Vz)     

    def init_calculation(self,m):
        self.h, self.hodd, (self.vx, self.vy, self.vz)  = self.rotatedHV(m)
        self.sm = self.generateSw(m)
        self.init_c = True
        s1 = 'initiation, m = '+str(m)
        self.log.Twrite2(s1)
        self.log.cut()

    def equilibrium_torque(self, eT, Ef=None, Gamma=None):
        r"""
        Torque in the quasi-equilibrium, related to m not being directed along easy axis
        """
        if Gamma is None:
            Gamma = self.Gamma
        
        if not self.init_c:
            return None
        if Ef is None:
            Ef = self.Ef
        sa = self.generateSw(eT)
        centers1 = self.KGrid.centers
        weights1 = self.KGrid.weights
        args1 = (self.rvecs, self.deg, self.cell, centers1, weights1, Ef, Gamma)
        R, Rmap =  EquilibriumTorqueFMproj(self.h, self.hodd, self.sm, sa, *args1)
        return R, Rmap
        
        

    def torque(self, eT, eV, Ef=None, Gamma=None,
                 KernelRe=resp.MFreal, KernelIm=resp.MFimag,
                   save_mark=None, Resolved = None, Resolved_maps = None, maps=True):
        r"""
        calculates SOT: 
        eT - spin direction (of torque
        eV - direction of velocity
        (!) - direction of magnetization must be alreasy set via "init_calculation"

        Ef - fermi energy
        Gamma - relaxation rate
        KernelRe, KernelIm - "kernels" of quantum-mechanical calculation

        save_mark - string to indicate same file (no file is saved with   save_mark=None)
        Resolved - put False if the model is made for "Resolved" calculations but they are not required in current run
        maps - adds k-distribution of Torque to the output informatiom/save-file
        mResolved_maps - adds k-distribution of "Resolved" Torque to the output informatiom/save-file (None: equal to Resolved)
        """

        if Gamma is None:
            Gamma = self.Gamma
        
        if not self.init_c:
            return None
        if Ef is None:
            Ef = self.Ef

        if Resolved is None:
            Resolved = self.Resolved

        if Resolved_maps is None:
            Resolved_maps = Resolved

        savedata = {}
        sa = self.generateSw(eT)
        v1 = eV[0]*self.vx + eV[1]*self.vy + eV[2]*self.vz
        centers1 = self.KGrid.centers
        weights1 = self.KGrid.weights

        args1 = (self.rvecs, self.deg, self.cell, centers1, weights1, KernelRe, KernelIm, Ef, Gamma)
        RR, RI, RmapR, RmapI = ResponceTorqueFMproj(self.h, self.hodd, self.sm, sa, v1, *args1)
        savedata['R'] = RR
        savedata['I'] = RI
        if maps:
            savedata['mapR'] = RmapR
            savedata['mapI'] = RmapI

        if Resolved:
            RRp = np.zeros(self.Nprj)
            RIp = np.zeros(self.Nprj)
            if Resolved_maps:
                mapsRRp = []
                mapsRIp = []
            for ip in range(self.Nprj):
                sa1 = self.generateSw(eT, ip)
                RR1, RI1, RmapR1, RmapI1 = ResponceTorqueFMproj(self.h, self.hodd, self.sm, sa1, v1, *args1)
                RRp[ip] = RR1
                RIp[ip] = RI1
                if Resolved_maps:
                    mapsRRp.append(RmapR1)
                    mapsRIp.append(RmapI1)
            RRp = np.array(RRp)
            RIp = np.array(RIp)
            sa2 = self.generateSw(eT, -10)
            RRout, RIout, RmapRout, RmapIout = ResponceTorqueFMproj(self.h, self.hodd, self.sm, sa2, v1, *args1)
            savedata['Rp'] = RRp
            savedata['Ip'] = RIp
            savedata['Rout'] = RRout
            savedata['Iout'] = RIout
            if Resolved_maps:
                savedata['mapR_prj'] = mapsRRp
                savedata['mapI_prj'] = mapsRIp
                savedata['mapR_out'] = RmapRout
                savedata['mapI_out'] = RmapIout
 
        if not save_mark is None:
            sfile0 = self.name + str(save_mark) + '.npz'
            sfile = os.path.join(self.fileDir, sfile0)
            np.savez(sfile, **savedata)
        
        self.log.Twrite2('torque calculated')
        self.log.write('v_dir = ' + str(eV))
        self.log.write('spin_dir = ' + str(eT))
        self.log.write('results saved : ' + sfile)
        self.log.write('')
        
        return RR, RI, savedata
        
        
        
        




