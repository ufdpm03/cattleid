# cattle_face_id_app.py
# -------------------------------------------------------------
# GatorRattler HerdID — UF/IFAS × FAMU
# Cattle Face ID — Herd Records (Streamlit prototype)
# -------------------------------------------------------------
# How to run:
#   pip install -r requirements.txt
#   streamlit run cattle_face_id_app.py
# -------------------------------------------------------------

from __future__ import annotations
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

# --- Optional deep features (recommended for stronger matching) ---
try:
    import torch
    from torchvision import models, transforms
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False

# --- Optional perceptual hash fallback ---
try:
    import imagehash
    _IMG_HASH_OK = True
except Exception:
    _IMG_HASH_OK = False

APP_TITLE = "GatorRattler HerdID — UF/IFAS × FAMU"
EMBED_DB_PATH = "cow_face_embeddings.jsonl"  # JSON Lines file for embeddings

VACCINE_CATALOG = [
    "Brucellosis",
    "Blackleg / 7-way Clostridial",
    "Clostridial 8-way",
    "IBR",
    "BVD",
    "PI3",
    "BRSV",
    "Leptospirosis",
    "Vibriosis",
    "Pinkeye",
    "Mannheimia/Pasteurella",
    "Scours (E. coli/Rotavirus/Coronavirus)",
]

REQUIRED_COLUMNS = [
    "tag", "name", "vaccinations", "dewormed_date", "calves", "notes"
]

# ------------------------ Utility helpers ------------------------
@st.cache_resource(show_spinner=False)
def _get_model_and_transform():
    if not _TORCH_OK:
        return None, None
    try:
        from torchvision import models, transforms
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        import torch
        model.fc = torch.nn.Identity()
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        tform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return model, tform
    except Exception:
        return None, None


def _prep_image(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((256, 256))
    return img


def _emb_from_pytorch(img: Image.Image) -> Optional[np.ndarray]:
    model, tform = _get_model_and_transform()
    if model is None or tform is None:
        return None
    try:
        import torch
        with torch.no_grad():
            x = tform(img).unsqueeze(0)
            vec = model(x).squeeze(0).cpu().numpy().astype(np.float32)
        vec /= (np.linalg.norm(vec) + 1e-9)
        return vec
    except Exception:
        return None


def _emb_from_phash(img: Image.Image) -> np.ndarray:
    if _IMG_HASH_OK:
        import imagehash
        h = imagehash.phash(img)
        i = int(str(h), 16)
        bits = np.array([(i >> k) & 1 for k in range(64)], dtype=np.float32)[::-1]
    else:
        bits = np.asarray(img.resize((16, 16))).astype(np.float32).reshape(-1)
    bits /= (np.linalg.norm(bits) + 1e-9)
    return bits


def image_to_embedding(pil_img: Image.Image) -> np.ndarray:
    pil_img = _prep_image(pil_img)
    vec = _emb_from_pytorch(pil_img)
    if vec is None:
        vec = _emb_from_phash(pil_img)
    return vec.astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))


# ------------------------ Embedding DB ------------------------
@dataclass
class EmbEntry:
    tag: str
    embedding: List[float]
    added_at: str


def load_embed_db(path: str = EMBED_DB_PATH) -> Dict[str, EmbEntry]:
    db: Dict[str, EmbEntry] = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                db[rec["tag"]] = EmbEntry(tag=rec["tag"], embedding=rec["embedding"], added_at=rec.get("added_at", ""))
    return db


def save_embed_db(db: Dict[str, EmbEntry], path: str = EMBED_DB_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for tag, ent in db.items():
            f.write(json.dumps({"tag": ent.tag, "embedding": ent.embedding, "added_at": ent.added_at}) + "\n")


# ------------------------ Records I/O ------------------------
DEFAULT_RECORDS = pd.DataFrame([{"tag": "1001", "name": "", "vaccinations": "", "dewormed_date": "", "calves": "", "notes": ""}])

def normalize_records(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["tag"] = df["tag"].astype(str)
    for c in ["vaccinations", "calves", "dewormed_date", "name", "notes"]:
        df[c] = df[c].fillna("").astype(str)
    return df[REQUIRED_COLUMNS]


def load_records(upload) -> pd.DataFrame:
    if upload is None:
        return normalize_records(DEFAULT_RECORDS)
    name = upload.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(upload)
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(upload)
    else:
        st.warning("Unsupported file type. Please upload CSV or Excel.")
        return normalize_records(DEFAULT_RECORDS)
    return normalize_records(df)


def serialize_list_field(x: str | List[str]) -> str:
    if isinstance(x, list):
        return ", ".join([str(i).strip() for i in x if str(i).strip()])
    return str(x)


def parse_list_field(x: str) -> List[str]:
    x = (x or "").strip()
    if not x:
        return []
    if x.startswith("[") and x.endswith("]"):
        try:
            arr = json.loads(x)
            return [str(i).strip() for i in arr if str(i).strip()]
        except Exception:
            pass
    return [t.strip() for t in x.split(",") if t.strip()]


# ------------------------ App UI ------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")

def _try_open(path: str):
    try:
        if os.path.exists(path):
            return Image.open(path)
    except Exception:
        pass
    return None

local_uf = _try_open("uf_logo.png")
local_famu = _try_open("famu_logo.png")

with st.sidebar:
    st.header("Branding")
    custom_name = st.text_input("App name", value=APP_TITLE)
    uf_logo = st.file_uploader("UF/IFAS logo (PNG/JPG)", type=["png","jpg","jpeg"], key="uf_logo")
    famu_logo = st.file_uploader("FAMU logo (PNG/JPG)", type=["png","jpg","jpeg"], key="famu_logo")
    st.caption("Tip: place 'uf_logo.png' and 'famu_logo.png' next to this script to auto-load.")

col_l, col_c, col_r = st.columns([1,2,1], vertical_alignment="center")
with col_l:
    if uf_logo is not None:
        st.image(Image.open(uf_logo), caption="UF/IFAS", use_column_width=True)
    elif local_uf is not None:
        st.image(local_uf, caption="UF/IFAS", use_column_width=True)
    else:
        st.markdown("**UF/IFAS**")
with col_c:
    st.markdown(f"<div style='text-align:center'><h1 style='margin-bottom:0'>{custom_name}</h1><p style='margin-top:4px'>Jointly developed by UF/IFAS & FAMU — Inspired by Rick (FAMU Farm Manager) & Stacy (UF/IFAS)</p></div>", unsafe_allow_html=True)
with col_r:
    if famu_logo is not None:
        st.image(Image.open(famu_logo), caption="FAMU", use_column_width=True)
    elif local_famu is not None:
        st.image(local_famu, caption="FAMU", use_column_width=True)
    else:
        st.markdown("**FAMU**")

st.divider()

if "records_df" not in st.session_state:
    st.session_state.records_df = DEFAULT_RECORDS.copy()
if "embed_db" not in st.session_state:
    st.session_state.embed_db = load_embed_db(EMBED_DB_PATH)

with st.sidebar:
    st.header("Data Files")
    rec_file = st.file_uploader("Upload herd records (CSV/XLSX)", type=["csv", "xlsx", "xls"], key="rec_upload")
    if rec_file is not None:
        st.session_state.records_df = load_records(rec_file)
        st.success("Records loaded.")

    st.markdown("**Download current data**")
    rec_csv = st.session_state.records_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download records CSV", data=rec_csv, file_name="herd_records_updated.csv", mime="text/csv")

    if st.session_state.embed_db:
        emb_json = "\n".join([
            json.dumps({"tag": e.tag, "embedding": e.embedding, "added_at": e.added_at})
            for e in st.session_state.embed_db.values()
        ]).encode("utf-8")
        st.download_button("Download embeddings JSONL", data=emb_json, file_name="cow_face_embeddings.jsonl", mime="application/json")

match_tab, enroll_tab, records_tab = st.tabs(["🔍 Match", "➕ Enroll / Update", "📋 Records"])

with match_tab:
    st.subheader("Match a cow by face")
    q_img_file = st.file_uploader("Upload a cow face photo", type=["jpg", "jpeg", "png"], key="q_img")
    top_k = st.slider("# of top matches to display", 1, 10, 3)

    query_vec = None
    if q_img_file is not None:
        img = Image.open(q_img_file)
        st.image(_prep_image(img), caption="Query (preprocessed)", use_column_width=True)
        query_vec = image_to_embedding(img)
        st.caption(f"Embedding length: {len(query_vec)}")

    if query_vec is not None and st.session_state.embed_db:
        sims: List[Tuple[str, float]] = []
        for tag, ent in st.session_state.embed_db.items():
            ref = np.array(ent.embedding, dtype=np.float32)
            sims.append((tag, cosine_sim(query_vec, ref)))
        sims.sort(key=lambda x: x[1], reverse=True)
        sims = sims[:top_k]

        st.markdown("**Top matches** (cosine similarity 0→1)")
        res_df = pd.DataFrame(sims, columns=["tag", "similarity"])
        st.dataframe(res_df, use_container_width=True)

        chosen_tag = st.selectbox("View records for tag:", [t for t, _ in sims])
        if chosen_tag:
            rec = st.session_state.records_df[st.session_state.records_df["tag"] == chosen_tag]
            if rec.empty:
                st.info("No record found for this tag in the uploaded spreadsheet.")
            else:
                row = rec.iloc[0]
                with st.expander(f"Details for Tag {chosen_tag}", expanded=True):
                    st.write({
                        "name": row.get("name", ""),
                        "vaccinations": parse_list_field(row.get("vaccinations", "")),
                        "dewormed_date": row.get("dewormed_date", ""),
                        "calves": parse_list_field(row.get("calves", "")),
                        "notes": row.get("notes", ""),
                    })
    elif query_vec is not None and not st.session_state.embed_db:
        st.warning("No enrolled faces yet. Go to the Enroll tab to add some.")

with enroll_tab:
    st.subheader("Enroll a new face or update records")
    e_img_file = st.file_uploader("Upload a cow face photo to ENROLL", type=["jpg", "jpeg", "png"], key="e_img")

    tags = st.session_state.records_df["tag"].astype(str).tolist()
    tag_mode = st.radio("Tag selection", ["Pick existing", "Enter new"], horizontal=True)
    if tag_mode == "Pick existing" and tags:
        sel_tag = st.selectbox("Select Tag", tags)
    else:
        sel_tag = st.text_input("Enter new Tag (unique)")

    st.markdown("### Health & History")
    existing_row = st.session_state.records_df[st.session_state.records_df["tag"] == str(sel_tag)]
    prev_vax, prev_deworm, prev_calves, prev_name, prev_notes = [], "", [], "", ""

    if not existing_row.empty:
        r0 = existing_row.iloc[0]
        prev_vax = parse_list_field(r0.get("vaccinations", ""))
        prev_deworm = r0.get("dewormed_date", "")
        prev_calves = parse_list_field(r0.get("calves", ""))
        prev_name = r0.get("name", "")
        prev_notes = r0.get("notes", "")

    col1, col2 = st.columns(2)
    with col1:
        name_val = st.text_input("Name (optional)", value=prev_name)
        vax_selected = st.multiselect("Vaccinations (check all that apply)", VACCINE_CATALOG, default=[v for v in prev_vax if v in VACCINE_CATALOG])
        extra_vax = st.text_input("Other vaccinations (comma-separated)")
        deworm_date = st.text_input("Dewormed date (YYYY-MM-DD)", value=prev_deworm)
    with col2:
        calves_input = st.text_input("Calf IDs (comma-separated)", value=serialize_list_field(prev_calves))
        notes_val = st.text_area("Notes", value=prev_notes)

    vax_all = list(dict.fromkeys([*vax_selected, *parse_list_field(extra_vax)]))

    if st.button("Enroll / Update", type="primary", disabled=(e_img_file is None or not sel_tag)):
        df = st.session_state.records_df.copy()
        tag_str = str(sel_tag)
        row_idx = df.index[df["tag"].astype(str) == tag_str].tolist()
        payload = {
            "tag": tag_str,
            "name": name_val,
            "vaccinations": serialize_list_field(vax_all),
            "dewormed_date": deworm_date,
            "calves": serialize_list_field(parse_list_field(calves_input)),
            "notes": notes_val,
        }
        if row_idx:
            df.loc[row_idx[0], REQUIRED_COLUMNS] = [payload[c] for c in REQUIRED_COLUMNS]
        else:
            import pandas as pd
            df = pd.concat([df, pd.DataFrame([payload])], ignore_index=True)
        st.session_state.records_df = normalize_records(df)

        try:
            pil = Image.open(e_img_file)
            emb = image_to_embedding(pil)
            ent = EmbEntry(tag=tag_str, embedding=emb.tolist(), added_at=datetime.utcnow().isoformat(timespec="seconds"))
            st.session_state.embed_db[tag_str] = ent
            save_embed_db(st.session_state.embed_db, EMBED_DB_PATH)
            st.success(f"Enrolled/updated Tag {tag_str} and saved face embedding.")
        except Exception as ex:
            st.error(f"Failed to compute/save embedding: {ex}")

    st.caption("Enrollment overwrites any previous embedding for the same tag.")

with records_tab:
    st.subheader("Herd records (from uploaded spreadsheet)")
    st.write("Ensure the following columns exist: ", ", ".join(REQUIRED_COLUMNS))

    edited = st.data_editor(
        st.session_state.records_df,
        num_rows="dynamic",
        use_container_width=True,
        key="records_editor",
    )

    if st.button("Save table edits to session"):
        st.session_state.records_df = normalize_records(edited)
        st.success("Saved edits.")

    st.divider()
    st.caption("Use the sidebar to download the updated records CSV and embeddings JSONL.")
