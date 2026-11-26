"""
CAD Model Retrieval - Interactive Web Interface
===============================================
A Streamlit frontend that lets users upload a 3D CAD model (.step) or pick an
example part, and retrieves the most similar models from the database using the
trained GNN encoder and FAISS vector search.

Layout is tuned for screen recording and projection: large type, high-contrast
colours (same palette as the slides), one screen per step.

@Changes:
  2026-11-11 (Eduardo Dall Igna): the app applies the training-time mask from config.json.
  2026-11-26 (Di Liu): presentation layout (large type, result gallery, side-by-side compare,
                       example parts, timings), cached processing so the page reacts instantly.
"""

import os
import sys
import time
import tempfile
import pathlib
import pickle

import numpy as np
import streamlit as st

import torch
from torch_geometric.data import Batch
import faiss

import plotly.graph_objects as go
import trimesh
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.StlAPI import StlAPI_Writer
from OCC.Core.STEPControl import STEPControl_Reader

# ==========================================
# Path Configuration (Allow importing from src/)
# ==========================================
ROOT_DIR = pathlib.Path(__file__).parent.absolute()
SRC_DIR = ROOT_DIR / "src"
sys.path.append(str(SRC_DIR))

from src.data_converter import build_pyg_graph
from src.networks import CADGraphEncoder
from src.features import get_transform, RAW_NODE_DIM, RAW_EDGE_DIM, NORM_NODE_DIM, NORM_EDGE_DIM
from src.run_config import load_run_config, load_encoder_weights

STEP_EXTENSIONS = (".step", ".stp")
MAX_EXAMPLES = 300

# Each dataset is fully self-contained: its own database, weights and raw STEP files
DATASETS = {
    "mfcad": {
        "title": "MFCAD",
        "about": "synthetic machined parts",
        "db_dir": ROOT_DIR / "checkpoints",
        "weights_dir": ROOT_DIR / "checkpoints",
        "index_file": "faiss_index.bin",
        "meta_file": "metadata.pkl",
        "step_dir": ROOT_DIR / "data" / "raw_step" / "mfcad",
        "build_hint": "python -m src.retrieval --build",
        "train_hint": "python -m src.train_unsupervised",
    },
    "fusion360": {
        "title": "Fusion 360",
        "about": "real user designs",
        "db_dir": ROOT_DIR / "checkpoints" / "fusion360",
        "weights_dir": ROOT_DIR / "checkpoints" / "fusion360",
        "index_file": "faiss_index_fusion360.bin",
        "meta_file": "metadata_fusion360.pkl",
        "step_dir": ROOT_DIR / "data" / "raw_step" / "fusion360",
        "build_hint": "python -m src.fusion360.retrieval_fusion360 --build --weights_dir ./checkpoints/fusion360",
        "train_hint": "python -m src.fusion360.train_unsupervised_fusion360",
    },
}

# Slide palette (high contrast on bright projectors)
BLUE, ORANGE, PURPLE, RED, INK = "#0065BD", "#C84B00", "#6A3D9A", "#B71C1C", "#1A1A1A"
QUERY_COLOR, MATCH_COLOR = "#E0A27A", "#9DB8DA"

st.set_page_config(
    page_title="CAD Part Search",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = f"""
<style>
html, body, [data-testid="stAppViewContainer"] {{ font-size: 19px; color: {INK}; }}
.block-container {{ max-width: 1680px; padding-top: 1.6rem; padding-bottom: 2rem; }}
h1 {{ font-size: 2.5rem !important; font-weight: 800 !important; color: {BLUE} !important; padding-bottom: .2rem !important; }}
h2 {{ font-size: 1.8rem !important; font-weight: 750 !important; margin-top: .6rem !important; }}
h3 {{ font-size: 1.4rem !important; }}
p, li, label, [data-testid="stMarkdownContainer"] p {{ font-size: 1.12rem; }}
[data-testid="stWidgetLabel"] p {{ font-size: 1.15rem !important; font-weight: 700 !important; }}
[data-testid="stFileUploaderDropzone"] {{ border: 3px dashed {BLUE}; background: #F3F8FD; padding: 1.3rem; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; }}
.subtitle {{ font-size: 1.25rem; color: #3D4651; margin: -.4rem 0 1.0rem 0; }}
.steps {{ display: flex; gap: .7rem; margin: .2rem 0 1.3rem 0; }}
.step {{ flex: 1; border-radius: 12px; padding: .65rem 1rem; color: white; font-weight: 700; font-size: 1.12rem;
         display: flex; align-items: center; gap: .6rem; }}
.step b {{ background: white; border-radius: 50%; width: 1.7rem; height: 1.7rem; display: inline-flex;
           align-items: center; justify-content: center; font-size: 1rem; }}
.kpis {{ display: flex; gap: .9rem; margin: .4rem 0 1.0rem 0; }}
.kpi {{ flex: 1; border: 2px solid #D5DCE4; border-radius: 12px; padding: .55rem 1rem; background: #FAFBFD; }}
.kpi .v {{ font-size: 1.75rem; font-weight: 800; line-height: 1.15; }}
.kpi .l {{ font-size: .95rem; color: #3D4651; }}
.tag {{ display: inline-block; padding: .15rem .7rem; border-radius: 999px; color: white; font-weight: 800; font-size: 1.05rem; }}
.sim {{ font-size: 1.1rem; font-weight: 700; margin-left: .5rem; }}
.bar {{ height: 12px; background: #E6E0EF; border-radius: 6px; overflow: hidden; margin: .35rem 0 .1rem 0; }}
.bar > div {{ height: 100%; background: {PURPLE}; }}
.fname {{ font-size: .8rem; color: #5B6672; word-break: break-all; margin-top: -.3rem; }}
</style>
"""


# ==========================================
# Small helpers
# ==========================================
def find_step_file(model_name, step_dir):
    """Looks up a model by name in the dataset's raw STEP folder and returns its path (or None)."""
    for ext in STEP_EXTENSIONS:
        candidate = step_dir / f"{model_name}{ext}"
        if candidate.exists():
            return candidate
    return None


def read_step(path):
    """Reads a STEP file with OCC; returns the shape or None."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != 1:
        return None
    reader.TransferRoots()
    return reader.OneShape()


def shape_to_mesh(shape):
    """Tessellates an OCC shape and returns (vertices, faces) as numpy arrays."""
    BRepMesh_IncrementalMesh(shape, 0.1, False, 0.3, True).Perform()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".stl") as tmp:
        stl_path = tmp.name
    StlAPI_Writer().Write(shape, stl_path)
    mesh = trimesh.load(stl_path)
    os.unlink(stl_path)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def mesh_figure(vertices, faces, color, height):
    """3D Plotly view with a fixed isometric camera, so every part is shown from the same angle."""
    fig = go.Figure(data=[go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=1.0, flatshading=True,
        lighting=dict(ambient=0.45, diffuse=0.85, roughness=0.5, specular=0.25, fresnel=0.1),
        lightposition=dict(x=100, y=200, z=150),
    )])
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="white",
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", camera=dict(eye=dict(x=1.5, y=-1.5, z=1.1))),
    )
    return fig


def show_mesh(mesh, color, height, key):
    if mesh is None:
        st.warning("3D view not available for this part.")
        return
    fig = mesh_figure(mesh[0], mesh[1], color, height)
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg, key=key)          # newer Streamlit
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg, key=key)  # older Streamlit


# ==========================================
# Cached heavy work
# ==========================================
@st.cache_resource(show_spinner=False)
def load_backend_system(dataset_key):
    """
    Loads the trained encoder, FAISS index and metadata once per dataset.
    The encoder architecture and feature mode come from <weights_dir>/config.json.
    Returns (encoder, index, metadata, run_config, error_msg).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DATASETS[dataset_key]
    weights_path = cfg["weights_dir"]

    index_file = cfg["db_dir"] / cfg["index_file"]
    meta_file = cfg["db_dir"] / cfg["meta_file"]
    if not index_file.exists() or not meta_file.exists():
        return None, None, None, None, f"{cfg['title']} database missing! Please run `{cfg['build_hint']}` first."

    index = faiss.read_index(str(index_file))
    with open(meta_file, "rb") as f:
        metadata = pickle.load(f)

    run_config, _ = load_run_config(weights_path)
    normalized = run_config["features"] == "normalized"
    encoder = CADGraphEncoder(
        node_in_dim=NORM_NODE_DIM if normalized else RAW_NODE_DIM,
        edge_in_dim=NORM_EDGE_DIM if normalized else RAW_EDGE_DIM,
        hidden_dim=run_config["hidden_dim"],
        out_dim=run_config["out_dim"],
        num_layers=run_config["num_layers"],
        pooling=run_config["pooling"],
    ).to(device)

    try:
        load_encoder_weights(encoder, weights_path, device)
    except FileNotFoundError:
        return None, None, None, None, f"{cfg['title']} model weights missing in `{weights_path}`! Please run `{cfg['train_hint']}` first."
    except RuntimeError as e:
        return None, None, None, None, f"{cfg['title']} weights don't match the model config in `{weights_path}`: {e}"
    encoder.eval()

    if index.d != run_config["out_dim"]:
        return None, None, None, None, (f"{cfg['title']} index dimension ({index.d}) does not match the encoder "
                                        f"(out_dim={run_config['out_dim']}). Rebuild it with `{cfg['build_hint']}`.")
    return encoder, index, metadata, run_config, None


@st.cache_data(show_spinner=False)
def list_example_files(step_dir):
    d = pathlib.Path(step_dir)
    if not d.is_dir():
        return []
    files = sorted(p.name for p in d.iterdir() if p.suffix.lower() in STEP_EXTENSIONS)
    return files[:MAX_EXAMPLES]


@st.cache_data(show_spinner=False, max_entries=256)
def mesh_from_step_file(path_str):
    try:
        shape = read_step(path_str)
        return None if shape is None else shape_to_mesh(shape)
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=32)
def run_query(file_bytes, dataset_key, top_k, exclude_name):
    """STEP bytes -> graph -> shape vector -> FAISS search. Cached, so widget changes don't recompute."""
    encoder, index, metadata, run_config, _ = load_backend_system(dataset_key)
    device = next(encoder.parameters()).device
    t0 = time.perf_counter()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".step") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        shape = read_step(tmp_path)
    finally:
        os.unlink(tmp_path)
    if shape is None:
        return {"error": "Could not read this STEP file."}
    try:
        graph = build_pyg_graph(shape)
    except Exception as e:
        return {"error": f"Could not convert the part into a graph: {e}"}
    if graph is None:
        return {"error": "The file was read, but no valid B-Rep faces were found."}
    t1 = time.perf_counter()

    transform = get_transform(run_config["features"], run_config.get("mask", "none"))
    if transform is not None:
        graph = transform(graph)
    batch = Batch.from_data_list([graph]).to(device)
    with torch.no_grad():
        vec = encoder(batch.x, batch.edge_index, batch.edge_attr, batch.batch).cpu().numpy().astype("float32")
    t2 = time.perf_counter()

    sims, idxs = index.search(vec, top_k + 1)
    t3 = time.perf_counter()

    hits = []
    for s, i in zip(sims[0], idxs[0]):
        if i == -1 or metadata[i] == exclude_name:
            continue
        hits.append((metadata[i], float(s)))
    hits = hits[:top_k]

    try:
        query_mesh = shape_to_mesh(shape)
    except Exception:
        query_mesh = None
    return {
        "error": None, "hits": hits, "mesh": query_mesh, "faces": int(graph.num_nodes),
        "vector": vec[0], "db_size": int(index.ntotal),
        "ms_graph": (t1 - t0) * 1000, "ms_vector": (t2 - t1) * 1000, "ms_search": (t3 - t2) * 1000,
    }


# ==========================================
# Page
# ==========================================
def steps_banner():
    items = [("1", "Upload a part", BLUE), ("2", "Graph + neural network", ORANGE),
             ("3", "Search the database", PURPLE), ("4", "Compare in 3D", PURPLE)]
    html = "".join(f'<div class="step" style="background:{c}"><b style="color:{c}">{n}</b>{t}</div>' for n, t, c in items)
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def kpis(res):
    vals = [(f"{res['faces']}", "faces in the query part", BLUE),
            (f"{len(res['vector'])}", "numbers in its shape vector", ORANGE),
            (f"{res['db_size']:,}", "parts searched", PURPLE),
            (f"{res['ms_search']:.1f} ms" if res["ms_search"] < 10 else f"{res['ms_search']:.0f} ms", "search time", PURPLE)]
    html = "".join(f'<div class="kpi"><div class="v" style="color:{c}">{v}</div><div class="l">{l}</div></div>'
                   for v, l, c in vals)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def result_header(rank, sim):
    pct = max(0.0, min(1.0, sim)) * 100
    st.markdown(
        f'<span class="tag" style="background:{PURPLE}">#{rank}</span>'
        f'<span class="sim">{pct:.1f} % similar</span>'
        f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>',
        unsafe_allow_html=True)


def render_page(dataset_key):
    cfg = DATASETS[dataset_key]
    st.title(f"3D CAD Part Search · {cfg['title']}")
    st.markdown(f'<div class="subtitle">Upload a part and find the most similar ones among the '
                f'{cfg["title"]} database ({cfg["about"]}). No labels needed.</div>', unsafe_allow_html=True)

    with st.spinner("Loading the model and the database..."):
        encoder, index, metadata, run_config, error_msg = load_backend_system(dataset_key)
    if error_msg:
        st.error(error_msg)
        st.stop()

    steps_banner()

    c1, c2, c3 = st.columns([2.2, 2.0, 1.2], gap="large")
    with c1:
        uploaded = st.file_uploader("Upload a STEP file", type=["step", "stp"], key=f"up_{dataset_key}")
    with c2:
        examples = list_example_files(str(cfg["step_dir"]))
        example = st.selectbox("...or pick an example part", ["(none)"] + examples, key=f"ex_{dataset_key}")
    with c3:
        top_k = st.slider("Results to show", 1, 9, 5, key=f"k_{dataset_key}")

    if uploaded is not None:
        file_bytes, query_name = uploaded.getvalue(), pathlib.Path(uploaded.name).stem
    elif example != "(none)":
        path = cfg["step_dir"] / example
        file_bytes, query_name = path.read_bytes(), path.stem
    else:
        st.info("Upload a STEP file or pick an example part to start the search.")
        return

    with st.spinner("Building the graph, computing the shape vector and searching..."):
        res = run_query(file_bytes, dataset_key, top_k, query_name)
    if res["error"]:
        st.error(res["error"])
        return

    kpis(res)

    # -- Query + result gallery ------------------------------------------------
    left, right = st.columns([1.15, 2.6], gap="large")
    with left:
        st.subheader("Query part")
        with st.container(border=True):
            st.markdown(f'<span class="tag" style="background:{RED}">QUERY</span>', unsafe_allow_html=True)
            show_mesh(res["mesh"], QUERY_COLOR, 380, key="q_main")
            st.markdown(f'<div class="fname">{query_name}</div>', unsafe_allow_html=True)
    with right:
        st.subheader(f"Top {len(res['hits'])} most similar parts")
        n_cols = 3
        for row_start in range(0, len(res["hits"]), n_cols):
            cols = st.columns(n_cols)
            for j, (name, sim) in enumerate(res["hits"][row_start:row_start + n_cols]):
                rank = row_start + j + 1
                with cols[j]:
                    with st.container(border=True):
                        result_header(rank, sim)
                        p = find_step_file(name, cfg["step_dir"])
                        show_mesh(mesh_from_step_file(str(p)) if p else None, MATCH_COLOR, 210, key=f"hit_{rank}")
                        st.markdown(f'<div class="fname">{name}</div>', unsafe_allow_html=True)

    # -- Side-by-side comparison ---------------------------------------------
    if res["hits"]:
        st.markdown("---")
        st.subheader("Compare side by side")
        labels = [f"#{i + 1}  ·  {max(0.0, s) * 100:.1f} % similar" for i, (_, s) in enumerate(res["hits"])]
        pick = st.radio("Result", labels, horizontal=True, key=f"cmp_{dataset_key}", label_visibility="collapsed")
        name, sim = res["hits"][labels.index(pick)]
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown(f'<span class="tag" style="background:{RED}">QUERY</span>', unsafe_allow_html=True)
            show_mesh(res["mesh"], QUERY_COLOR, 480, key="q_cmp")
        with b:
            result_header(labels.index(pick) + 1, sim)
            p = find_step_file(name, cfg["step_dir"])
            show_mesh(mesh_from_step_file(str(p)) if p else None, MATCH_COLOR, 480, key="m_cmp")

    st.caption(f"Model: {run_config['num_layers']} GINE layers, {run_config['pooling']} pooling, "
               f"{run_config['out_dim']}-number shape vector, {run_config['features']} features · "
               f"graph {res['ms_graph']:.0f} ms · vector {res['ms_vector']:.0f} ms · search {res['ms_search']:.1f} ms")


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    pages = [
        st.Page(lambda: render_page("mfcad"), title="MFCAD", icon="⚙️", url_path="mfcad", default=True),
        st.Page(lambda: render_page("fusion360"), title="Fusion 360", icon="🧩", url_path="fusion360"),
    ]
    try:
        nav = st.navigation(pages, position="top")   # Streamlit >= 1.46: tabs at the top, no sidebar needed
    except TypeError:
        nav = st.navigation(pages)                   # older Streamlit: pages in the sidebar
    nav.run()


if __name__ == "__main__":
    main()
