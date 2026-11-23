import numpy as np
import numba as nb
import scipy as sp

r"""
Collection of different function used to calculate qunatum-mechanical responces

'Morkousov-Fabian formula' (MF) refers to the theory applied in the articles
[1]
[2]

'Quantum Boltzman' (QB) refers to the quantum Boltzman equation

"""


__all__ = ['MFimag', 'MFreal']


GFzero = 1e-7

@nb.njit
def MFimag(e1, e2, ef, G):
    r"""
    'Morkousov-Fabian formula', imaginary part
    """
    if np.abs(e1-e2)<GFzero:
        return 0.0
    x1 = e1-ef
    x2 = e2-ef
    g1 = x1*x1 + G*G
    g2 = x2*x2 + G*G
    T1 = G*(x2-x1)/(g1*g2)
    T2 = 2*G/( (x1-x2)*g2 )
    T3a = 2/(x1-x2)**2
    L1 = (x2-1j*G)/(x1-1j*G)
    L2 = np.imag( np.log(L1)   )
    T3 = T3a*L2
    return (T1+T2+T3)/(2*np.pi)

@nb.njit
def MFreal(e1, e2, ef, G):
    r"""
    'Morkousov-Fabian formula', real part
    """
    x1 = e1-ef
    x2 = e2-ef
    g1 = x1*x1 + G*G
    g2 = x2*x2 + G*G
    return G*G/(g1*g2)

    