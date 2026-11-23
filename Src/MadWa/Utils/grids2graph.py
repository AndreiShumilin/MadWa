import numpy as np
import numba as nb
import scipy as sp

import matplotlib.pyplot as plt
import matplotlib.pylab as pl
import matplotlib 

from . import utils as ut




__all__ = ['get_first_brillouin_zone_2D', 'plotCell', 'PlotGrid2D', 'draw_cell_val',
          'vec2bz1_2D','PlotGrid2D_val_brl']




def get_first_brillouin_zone_2D(rcell):
    """
    Compute the vertices and edges of the first Brillouin zone
    (Wigner-Seitz cell of the reciprocal lattice) for a 2D lattice.

    Parameters
    ----------
    b1, b2 : array-like, shape (2,)
        Reciprocal lattice vectors.

    Returns
    -------
    vertices : np.ndarray, shape (M, 2)
        Vertices of the BZ polygon, in order.
    edges : list of tuples
        Each tuple is (point_a, point_b) — two (x,y) arrays defining a BZ edge.
    """
    b1 = np.asarray(rcell[0][:2], dtype=float)
    b2 = np.asarray(rcell[1][:2], dtype=float)
    
    # Generate a grid of reciprocal lattice points around the origin
    neighbors = []
    for i in range(-3, 4):
        for j in range(-3, 4):
            neighbors.append(i * b1 + j * b2)
    neighbors = np.array(neighbors)

    # Voronoi tessellation: the BZ is the Voronoi cell of the origin
    vor = sp.spatial.Voronoi(neighbors)

    # Find the index of the origin point in the Voronoi input
    origin_idx = np.argmin(np.linalg.norm(neighbors, axis=1))

    # Collect the vertices of the Voronoi region belonging to the origin
    region_idx = vor.point_region[origin_idx]
    vertex_indices = vor.regions[region_idx]
    vertices = vor.vertices[vertex_indices]

    # Order vertices by angle for a clean polygon
    angles = np.arctan2(vertices[:, 1], vertices[:, 0])
    vertices = vertices[np.argsort(angles)]

    # Build edges as consecutive vertex pairs (closing the polygon)
    edges = [(vertices[i], vertices[(i + 1) % len(vertices)])
             for i in range(len(vertices))]

    return vertices, edges




def plotCell(vert, lw=0.3):
    r"""
    plot a single cell by lines (based on vertixies)
    """
    xx1 = [vert[0][0], vert[2][0]]
    xx2 = [vert[2][0], vert[3][0]]
    xx3 = [vert[3][0], vert[1][0]]
    xx4 = [vert[1][0], vert[0][0]]

    yy1 = [vert[0][1], vert[2][1]]
    yy2 = [vert[2][1], vert[3][1]]
    yy3 = [vert[3][1], vert[1][1]]
    yy4 = [vert[1][1], vert[0][1]]
    plt.plot(xx1, yy1, 'k-', linewidth=lw)
    plt.plot(xx2, yy2, 'k-', linewidth=lw)
    plt.plot(xx3, yy3, 'k-', linewidth=lw)
    plt.plot(xx4, yy4, 'k-', linewidth=lw)


def PlotGrid2D(Gr, plotcells=False, msize=0.75):
    r"""
    Plot the grid:
    centers are ploted as dots with size msize
    if plotcells is True, also plots cells by lines
    """
    plt.figure(figsize=(15,15))
    x = Gr.centers[...,0]
    y = Gr.centers[...,1]
    plt.plot(x,y,'D', ms=msize)
    if plotcells:
        for i in range(Gr.N):
            plotCell(Gr.Lvertices[i])
    plt.show()



def draw_cell_val(ax, corners, value, cmap=pl.cm.bwr):
    """
    Draws a quadrilateral defined by corners and filled with color based on value and cmap

    ax : matplotlib Axes
    corners : array-like, shape (4, >2) Four (x, y) corner points of the cell.
    value in [0,1] : determines the cell color.
    cmap : matplotlib Colormap
    """
    color = cmap(value)
    c = corners
    corners2 = np.array([(c[0][0],c[0][1]), (c[1][0],c[1][1]),(c[3][0],c[3][1]),(c[2][0],c[2][1])  ])
    polygon = matplotlib.patches.Polygon(corners2, closed=True, facecolor=color, edgecolor='none')
    ax.add_patch(polygon)

def vec2bz1_2D(k, rcell, dN=3):
    r"""
    calculates the displacement required to put vector k in the first Brilluen zone 
    defined by reciprocal cell rcell
    """
    b1,b2,b3 = rcell
    v = np.zeros(3)
    ak1 = np.linalg.norm(k)
    for nx in range(-dN,dN+1):
        for ny in range(-dN,dN+1):
            v2 = nx*b1 + ny*b2
            k2 = k+v2
            ak2 = np.linalg.norm(k2)
            if ak2<ak1:
                #print(v)
                v = v2
                ak1 = ak2
    return v


def PlotGrid2D_val_brl(Gr, val, cmap=pl.cm.bwr, 
                       dN=4, vcut=1e-2, Fsize=7,
                      vmax=None, makeFig=True, ax1=None):
    r"""
    plot a distribution of some value over 1-st Brilluen zone

    Gr - k-grid
    val - array of values/per cell of k-grid
    cmap - colormap to use
    
    dN - used to identify 1st Brullien zone
    vcut - cunsides relative values with abs<vcut as zeros
    Fsize - figure size

    vmax - "user-set" absolute maximum value
    makeFig - if false, the figure should be made outside the functions 
              and the axis ax1 should be provided

    -----
    returns maximum absolute value of val, which is used as a normalization
    """
    
    if makeFig:
        fig, ax = plt.subplots(figsize=(Fsize,Fsize))
    else:
        ax = ax1

    cells = []
    for i in range( Gr.N):
        cen1 = Gr.centers[i]
        dv = vec2bz1_2D(cen1, Gr.rcell, dN=dN)
        cell1 = np.array([cv+dv for cv in Gr.Lvertices[i]])
        cells.append(cell1)
        
    VAmax0 = np.max(np.abs(val))
    if vmax is None:
        VAmax = VAmax0
    else:
        VAmax = vmax
        
    val1 = (val + VAmax)/(2*VAmax) 
    for i in range(Gr.N):
        if np.abs(val1[i] - 0.5)<vcut:
            val1[i] = 0.5
            
    for i in range(Gr.N):
        draw_cell_val(ax, cells[i], val1[i], cmap=cmap)

    bz_vert, bz_edges = get_first_brillouin_zone_2D(Gr.rcell)
    bz_xx = [e[0][0] for e in bz_edges] + [bz_edges[-1][1][0],]
    bz_yy = [e[0][1] for e in bz_edges] + [bz_edges[-1][1][1],]
    plt.plot(bz_xx, bz_yy, 'k-')

    ax.set_xlim(-1.5,1.5)
    ax.set_ylim(-1.5,1.5)
    return VAmax0

