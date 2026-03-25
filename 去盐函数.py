from rdkit import Chem
from rdkit.Chem import AllChem,rdMolDescriptors

mol = 'c1ccccc1'
def remove_salt():
    frags = Chem.GetMolFrags(mol,asMols=True,sanitizeFrags=True)
    if frags is None:
        return mol
    largest= max(frags,key=lambda m:rdMolDescriptors.CalcNumHeavyAtoms(m))
    return largest