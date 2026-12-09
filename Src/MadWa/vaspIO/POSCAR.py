import numpy as np


DirectFlags = ['Direct', 'direct']
CartesianFlags = ['Cartesian', 'cartesian']

SelectiveDynFlags = ['Selective dynamics']



class Atom:
    def __init__(self, Name, Spec, coo):
        self.Name = Name
        self.Spec = Spec
        self.coo = coo


class POSCAR:
    r"""
    Class containing data from POSCAR
    when correctly created, contains the following fields:
    
    comments = 1st line of POSCAR
    sc = scaling factor (is not correctly accounted now)
   
    cell = unit cell
    a1, a2, a3 = direct vectors

    Nsp = number of atomic spaceis
    AtSpecs = atomic species

    Nat = number of atoms
    NsSpecs = number of atoms per type 
    
    CoorSystem = POSCAR line containing coordinate type
    direct = is coordinates direct (False means "Cartesian")
    
    SpecDict = dictionary types -> atoms of this type
    coordsAr = all atomic coordinates (Cartesian) in an array
    """
    def __init__(self):
        self.created = False

    def coordsByType(self, tp):
        if not self.created:
            print('Problem: Not created properly')
            return None
                        
        if not tp in self.SpecDict.keys():
            print('Problem: no such atoms, :', tp)

        cooA = []
        for at in self.SpecDict[tp]:
            cooA.append(at.coo)
        return np.array(cooA)

    def checkSym(self, symFoo, quite=False, Nx=2, Ny=2, Nz=1, Prec=0.1, details=False):
        r"""
        check if a symmetry is valid
        symFoo - a function of coordinates (Cartesian coords -> Cartesian coords)
        Nx, Ny, Nz - maximum displacemets in unit cells to look for the counterpart
        Prec - precision in atomic coordinates (angstr)
        quite - wether to show per-type result

        details - detailed information
        r"""
        Good = True
        cell = self.cell
        for ty in self.AtSpecs:
            acoo = self.coordsByType(ty)
            N1 = acoo.shape[0]
            iOk = 0
            for i in range(N1):
                coo0 = acoo[i]
                cooS = symFoo(coo0)
                localOk = False
                for j in range(N1):
                    for idx in range(-Nx, Nx+1):
                        for idy in range(-Ny, Ny+1):
                            for idz in range(-Nz, Nz+1):
                                coo1 = acoo[j] + idx*cell[0] + idy*cell[1] + idz*cell[2]
                                miss = cooS - coo1
                                if np.linalg.norm(miss) < Prec:
                                    localOk = True
                                    if details:
                                        print(ty,', ',coo0, ' -> ', coo1, ';', idx, idy, idz)
                if localOk:
                    iOk += 1
                else:
                    if details:
                        print(ty,', ',coo0, ' ->  Nothing: ', cooS)
            if iOk != N1:
                Good = False
            if not quite:
                print(ty, ' : ', iOk,'/',N1)
        return Good

def checkFlags(Flags, ln):
    res = False
    for fl in Flags:
        if fl in ln:
            res = True
    return res

def readCoo(line, direct=False, cell=None):
    lln = line.split()
    coo0 = np.array([float(lln[0]), float(lln[1]), float(lln[2])], dtype=np.float64)
    if direct:
        coo1 = coo0[0]*cell[0] + coo0[1]*cell[1] + coo0[2]*cell[2]
    else:
        coo1 = coo0
    return coo1

def readPOSCAR(file):
    
    POS = POSCAR()
    
    f = open(file)
    lines = f.readlines()
    POS.comments = lines[0]
    POS.sc = float(lines[1])

    cell = np.loadtxt(lines[2:5])
    POS.cell = cell

    POS.a1 = cell[0]
    POS.a2 = cell[1]
    POS.a3 = cell[2]

    iLn = 5

    lln = lines[iLn].split()
    if lln[0][0].isalpha():
        ### if we see a Letter here, this is the line with atomic scecies
        AtSpecsExist = True
        AtSpecs = lln
        iLn +=1
        #print(AtSpecs)
        NSpecs = len(AtSpecs)
    else:
        AtSpecsExist = False

    lln = lines[iLn].split()
    NsSpecs = [int(el) for el in lln]
    NsSpecs = np.array(NsSpecs)
    Nat = np.sum(NsSpecs)
    if not AtSpecsExist:
        NSpecs = len(NsSpecs)
        AtSpecs = ['X'+str(i)+'_' for i in range(NSpecs)]
    POS.AtSpecs = AtSpecs
    POS.NsSpecs = NsSpecs
    POS.Nsp  = NSpecs
    POS.Nat = Nat
    iLn += 1

    lln = lines[iLn].split()
    POS.CoorSystem = lln[0]
    if checkFlags(DirectFlags, lines[iLn]):
        POS.direct = True
    else:
        POS.direct = False
    iLn += 1

    POS.SpecDict = {}
    coordsAr = []
    for isp, sp in enumerate(POS.AtSpecs):
        POS.SpecDict[sp] = []
        for iat in range(POS.NsSpecs[isp]):
            coo = readCoo(lines[iLn], direct=POS.direct, cell=POS.cell) 
            name = sp + str(iat+1)
            at = Atom(name, sp, coo)

            coordsAr.append(coo)
            POS.SpecDict[sp].append(at)
            iLn += 1
    coordsAr = np.array(coordsAr)    
    POS.coordsAr = coordsAr
    
    f.close()
    POS.created = True
    return POS
    