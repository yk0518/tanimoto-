# app.py
import io
import pickle
import streamlit as st
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Draw
from PIL import Image

INDEX_FILE = "data/library_index_1.pkl"

st.set_page_config(page_title="分子相似性筛选工具", layout="wide")
st.title("🧪 基于 RDKit 的分子相似性筛选工具（增强版）")
st.write("输入目标分子 SMILES，从库中检索最相似分子；支持阈值过滤与 CSV 下载。")


@st.cache_resource
def load_index(index_file):
    with open(index_file, "rb") as f:
        idx = pickle.load(f)
    return idx


def smiles_to_mol(smi: str):
    return Chem.MolFromSmiles(smi)


def mol_to_fp(mol, radius=2, n_bits=2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def mol_image(mol, size=(280, 280)):
    return Draw.MolToImage(mol, size=size)


def run_search(query_smi, index_data, top_n=10, min_similarity=0.0):
    records = index_data["records"]
    radius = index_data["radius"]
    n_bits = index_data["n_bits"]

    query_mol = smiles_to_mol(query_smi)
    if query_mol is None:
        return None, "目标 SMILES 无效，请检查输入。"

    query_fp = mol_to_fp(query_mol, radius=radius, n_bits=n_bits)
    fps = [r["fp"] for r in records]

    # 批量相似度计算（比逐条快）
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, fps)

    results = []
    for rec, sim in zip(records, sims):
        if sim >= min_similarity:
            results.append({
                "name": rec["name"],
                "smiles": rec["smiles"],
                "similarity": float(sim),
            })

    results.sort(key=lambda x: x["similarity"], reverse=True)
    results = results[:top_n]

    return (query_mol, results), None


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------
# 加载索引
# -----------------------------
try:
    index_data = load_index(INDEX_FILE)
except Exception as e:
    st.error(f"索引加载失败：{e}")
    st.stop()

num_records = len(index_data.get("records", []))
meta = index_data.get("meta", {})

st.success(f"已加载分子库索引：{num_records} 条分子")
with st.expander("索引信息"):
    st.json({
        "radius": index_data.get("radius"),
        "n_bits": index_data.get("n_bits"),
        "meta": meta
    })

# -----------------------------
# 参数区
# -----------------------------
st.sidebar.header("检索参数")
top_n = st.sidebar.slider("Top-N", min_value=1, max_value=100, value=10, step=1)
min_similarity = st.sidebar.slider("最小相似度阈值", min_value=0.0, max_value=1.0, value=0.2, step=0.01)

col1, col2 = st.columns([2, 1])

with col1:
    query_smi = st.text_input("请输入目标分子 SMILES：", value="c1ccccc1O")

with col2:
    uploaded_img = st.file_uploader("可选：上传图片(仅展示)", type=["png", "jpg", "jpeg"])
    if uploaded_img:
        img = Image.open(uploaded_img)
        st.image(img, caption="上传图片", width=220)
        st.caption("注：当前版本不做图片转SMILES识别")

# -----------------------------
# 执行检索
# -----------------------------
if st.button("开始检索", type="primary"):
    output, err = run_search(
        query_smi=query_smi,
        index_data=index_data,
        top_n=top_n,
        min_similarity=min_similarity
    )

    if err:
        st.error(err)
        st.stop()

    query_mol, results = output

    st.subheader("目标分子")
    st.image(mol_image(query_mol), caption=f"Query: {query_smi}", width=260)

    if not results:
        st.warning("没有满足阈值条件的分子。请降低最小相似度阈值。")
        st.stop()

    st.subheader(f"检索结果（Top-{len(results)}）")
    df = pd.DataFrame(results)
    st.dataframe(df, use_container_width=True)

    # 下载按钮
    csv_bytes = df_to_csv_bytes(df)
    st.download_button(
        label="⬇️ 下载结果 CSV",
        data=csv_bytes,
        file_name="similarity_results.csv",
        mime="text/csv"
    )

    # 分子结构展示
    st.markdown("### 结构预览")
    cols = st.columns(3)
    for i, row in enumerate(results, start=1):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        with cols[(i - 1) % 3]:
            st.image(mol_image(mol, size=(220, 220)))
            st.caption(f"#{i} {row['name']}")
            st.caption(f"Sim: {row['similarity']:.4f}")
            st.code(row["smiles"], language="text")