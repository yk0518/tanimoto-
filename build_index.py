import os
import json
import pickle
from collections import Counter
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

# -------------------------
# 配置
# -------------------------
INPUT_JSON = "data/chemistry.pub_indole_compounds_substructure.json"
OUTPUT_PKL = "data/library_index_1.pkl"

RADIUS = 2
N_BITS = 2048

# 是否去盐（多组分时保留最大片段）
REMOVE_SALTS = True

# 是否去重（按 canonical smiles）
DEDUP = True


# -------------------------
# 工具函数
# -------------------------
#解析json数据
def load_records_from_json(json_file):
    """读取 JSON，返回 [{'smiles':..., 'name':...}, ...]"""
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("JSON 顶层必须是 list")

    records = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        smi = item.get("smiles", "")
        if not isinstance(smi, str) or not smi.strip():
            continue

        # name 优先级：name > id > 自动编号
        name = item.get("name") or item.get("id") or f"mol_{i}"
        records.append({"smiles": smi.strip(), "name": str(name)})
    return records


def get_largest_fragment_mol(mol):
    """
    去盐：若为多组分（A.B.C），保留“重原子数最多”的片段。
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True) #将盐类或混合物分成多个组分，asMols -- 为False表示返回原子索引，为True表示返回由碎片分子对象组成的列表,sanitizeFrags -- 为True表示对碎片分子进行化学审查，是否违背化学规则
    if not frags:
        return mol
    largest = max(frags, key=lambda m: rdMolDescriptors.CalcNumHeavyAtoms(m))  #rdMolDescriptors.CalcNumHeavyAtoms用来计算分子中的重原子(除H以外的原子)个数，然后用max进行比较出最大片段的分子
    return largest


def standardize_smiles(smi, remove_salts=True):
    """
    返回: (mol_std, canonical_smiles)；失败返回 (None, None)
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None

    if remove_salts:
        mol = get_largest_fragment_mol(mol)
        if mol is None:
            return None, None

    # 再转一次确保结构一致性
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) #返回标准的smiles字符串，canonical -- 为True表示将分子标准化，isomericSmiles -- 为True表示将立体化学的信息包括在smiles字符串里面
    mol2 = Chem.MolFromSmiles(can)
    if mol2 is None:
        return None, None

    return mol2, can


def build_index(
    input_json=INPUT_JSON,
    output_pkl=OUTPUT_PKL,
    radius=RADIUS,
    n_bits=N_BITS,
    remove_salts=REMOVE_SALTS,
    dedup=DEDUP,
):
    raw_records = load_records_from_json(input_json)

    stats = Counter() #用于计数，不用担心报错，就算键不存在也会继续计数，不会报错
    seen = set() #用于去重
    indexed = []

    for rec in raw_records:
        stats["input_records"] += 1
        raw_smi = rec["smiles"]
        raw_name = rec["name"]

        mol_std, can_smi = standardize_smiles(raw_smi, remove_salts=remove_salts)
        if mol_std is None or not can_smi:
            stats["invalid_smiles"] += 1
            continue

        if dedup and can_smi in seen:
            stats["duplicates_removed"] += 1
            continue

        seen.add(can_smi)

        fp = AllChem.GetMorganFingerprintAsBitVect(mol_std, radius, nBits=n_bits)

        indexed.append({
            "name": raw_name,
            "smiles": can_smi,         # 存标准化后的 canonical smiles
            "fp": fp
        })
        stats["valid_kept"] += 1

    os.makedirs(os.path.dirname(output_pkl), exist_ok=True)
    with open(output_pkl, "wb") as f:
        pickle.dump({
            "radius": radius,
            "n_bits": n_bits,
            "records": indexed,
            "meta": {
                "input_json": input_json,
                "remove_salts": remove_salts,
                "dedup": dedup,
                "num_records": len(indexed),
            }
        }, f)

    print("====== Build Index Summary ======")
    print(f"Input records           : {stats['input_records']}")
    print(f"Invalid smiles skipped  : {stats['invalid_smiles']}")
    print(f"Duplicates removed      : {stats['duplicates_removed']}")
    print(f"Final kept molecules    : {stats['valid_kept']}")
    print(f"Saved index             : {output_pkl}")


if __name__ == "__main__":
    build_index()