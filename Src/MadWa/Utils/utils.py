import numpy as np
import numpy.linalg as la

import numba as nb

__all__ = ['ex','ey','ez','cellVolume','makebasis']


gen_zero = 1e-7

ex = np.array((1.0, 0.0, 0.0), dtype=np.float64)
ey = np.array((0.0, 1.0, 0.0), dtype=np.float64)
ez = np.array((0.0, 0.0, 1.0), dtype=np.float64)


s0 = np.array( ((1,0),(0,1)), dtype=np.complex128)   
sx = np.array( ((0,1),(1,0)), dtype=np.complex128)   
sy = np.array( ((0,-1j),(1j,0)), dtype=np.complex128)   
sz = np.array( ((1,0),(0,-1)), dtype=np.complex128)  


@nb.njit
def cellVolume(cell, Dim2D = False):
    a1 = cell[0,...]
    a2 = cell[1,...]
    a3 = cell[2,...]

    if Dim2D:
        a12 = np.cross(a1,a2)
        cellV = np.sqrt(np.sum(a12*a12))
    else:
        a12 = np.cross(a1,a2)
        cellV = np.dot(a12,a3)
    return np.abs(cellV)

@nb.njit
def makebasis(v, dmin=0.01):
    r"""
    creates a basis where v would be along z
    """
    az = v/np.linalg.norm(v)
    vy = np.cross(az,ex)
    if np.linalg.norm(vy) < dmin:
        vy = np.cross(v,ey)
    ay = vy / np.linalg.norm(vy)
    vx = np.cross(ay,az)
    ax = vx / np.linalg.norm(vx)
    return ax,ay,az



def make_reciprocal_cell(cell):
    a1 = cell[0]
    a2 = cell[1]
    a3 = cell[2]
    V = cellVolume(cell, Dim2D = False)

    b1 = 2*np.pi*(np.cross(a2,a3))/V
    b2 = 2*np.pi*(np.cross(a3,a1))/V
    b3 = 2*np.pi*(np.cross(a1,a2))/V

    #Kcell = np.array([b1,b2,b3], dtype=np.float64)
    Kcell = np.zeros((3,3), dtype=np.float64)
    Kcell[0] = b1
    Kcell[1] = b2
    Kcell[2] = b3

    return Kcell




def make_2Dreciprocal_cell(cell):
    r"""
    make a 2D reciprocal cell:
    it takes a1 and a2 vectors as a cell vectors (they must be in xy-plane) 
    and makes a3=ez
    to keep reciprocal vectors b1, b2 in xy-plane
    """
    cell1 = cell.copy()
    cell1[2] = ez
    Kcell = make_reciprocal_cell(cell)
    return Kcell




@nb.njit
def fractional_to_cartesian(kfrac, recip):
    return kfrac @ recip

@nb.njit
def get_kpath(points, recp=None, N=30):
    r"""
    Generates k-path from the keypoints "points"
    if recp is None, "points" are treated as real coordinates
    othervise they are considered as fractional coordinates based on reciprocal cell recp
    N - nuber of points per branch of the k-path
    """
    
    if recp is None:
        Points = points
    else:
        Points = fractional_to_cartesian(points, recp)
    
    # Calculate total number of points: (num_segments * N) + 1
    num_segments = len(Points) - 1
    total_pts = num_segments * N + 1
    
    # PRE-ALLOCATE arrays instead of using kpoi.append()
    # This is much faster and solves all "Type Determination" errors
    kpoi = np.zeros((total_pts, 3), dtype=np.float64)
    xx = np.zeros(total_pts, dtype=np.float64)
    Xmarks = np.zeros(len(Points), dtype=np.float64)

    # Initialize first point
    kpoi[0] = Points[0]
    xx[0] = 0.0
    Xmarks[0] = 0.0
    
    current_idx = 1
    length = 0.0

    for i in range(num_segments):
        for j in range(N):
            # Calculate interpolation
            # Use float(N) to ensure floating point division
            k = ((N - j - 1) / N) * Points[i] + ((j + 1) / N) * Points[i + 1]
            
            # Now dk is clearly (array - array)
            dk = k - kpoi[current_idx - 1]
            length += np.sqrt(np.sum(dk**2))
            
            kpoi[current_idx] = k
            xx[current_idx] = length
            current_idx += 1
            
        Xmarks[i + 1] = length
        
    return kpoi, xx, Xmarks


@nb.njit
def FindRv(rvAr, rv1):
    r"""
    tries to find r-vector rv1 in the 
    array of r-vectors rvAr

    retuns the index and a boolean (found or not)
    """
    Nr = rvAr.shape[0]
    found = False
    ifou = -1
    for i in range(Nr):
        if (rvAr[i] == rv1).all():
            ifou = i
            found = True
            break
    return ifou, found


def RelativeIncellCoo(co1, cell):
    co2 = np.linalg.solve(np.transpose(cell), co1)
    return co2


def findAtomSymb(rco, Atoms, cell, prec=3e-2):
    found = False
    sy = 'At'
    for iat, at in enumerate(Atoms):
        coA = at[1]
        coAr = RelativeIncellCoo(coA, cell)
        if np.linalg.norm(coAr - rco) < prec:
            found = True
            sy = at[0]
    return sy, found

@nb.njit
def vecKron(psi1, psi2):
    N = len(psi1)
    psi1c = psi1.copy()
    psi1T = psi1c.reshape((N,1))
    return np.kron(psi1T,psi2)

def getPsi(TB, k, ib):
    r"""
    gets the wavefunction, based on tight-binding model (TB)
    k-point (k) and number of band (ib)
    """
    Hk = TB.get_Hk(k)
    Nw = TB.num_wann
    eig, evec = np.linalg.eigh(Hk)
    psi =  evec[...,ib]
    return psi


def spectrum(TB, kk):
    r"""
    calculated the spectrum at the set of k-points kk
    """
    Nk = len(kk)
    ens = np.zeros((Nk, TB.num_wann))
    for ik,k in enumerate(kk):
        Hk = TB.get_Hk(k)
        eig1 = np.linalg.eigvalsh(Hk)
        ens[ik] = eig1
    return ens



