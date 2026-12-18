import os
import json
import sqlite3
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from skimage.morphology import skeletonize

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "fingerprints.db"

st.set_page_config(page_title="IntelliFinger | Fingerprint System", page_icon="🖐️", layout="wide")

# --- Futuristic animated UI theme ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@500;600;700&display=swap');

:root {
  --neon: #55e6ff;
  --violet: #a78bfa;
  --panel: rgba(13, 24, 48, .76);
  --line: rgba(91, 220, 255, .24);
}
.stApp {
  background:
    radial-gradient(ellipse at 12% 8%, rgba(0, 194, 255, .16), transparent 34%),
    radial-gradient(ellipse at 88% 18%, rgba(139, 92, 246, .18), transparent 32%),
    linear-gradient(135deg, #050b18 0%, #0a1428 48%, #090d20 100%);
  color: #eaf6ff;
  font-family: 'Inter', sans-serif;
}
.stApp:before {
  content: "";
  position: fixed; inset: 0; pointer-events: none; z-index: 0;
  opacity: .16;
  background-image: linear-gradient(rgba(100,210,255,.10) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(100,210,255,.10) 1px, transparent 1px);
  background-size: 42px 42px;
  mask-image: linear-gradient(to bottom, black, transparent 90%);
}
.block-container { max-width: 1450px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1, h2, h3 { color: #f3fbff !important; letter-spacing: -.035em; }
h1 {
  font-family: 'Orbitron', sans-serif !important;
  font-size: clamp(2.1rem, 5vw, 3.5rem) !important;
  text-shadow: 0 0 18px rgba(67,211,255,.48);
  animation: titleGlow 4s ease-in-out infinite alternate;
}
h2, h3 { text-shadow: 0 0 14px rgba(74,210,255,.16); }
p, label, .stMarkdown, .stCaption { color: #c7d9ee; }
[data-testid="stHeader"] { background: rgba(5,11,24,.35); }
[data-testid="stSidebar"] { background: rgba(7,15,31,.92); }
div[data-testid="stTabs"] button {
  color: #b9d5ec; border-radius: 12px 12px 4px 4px;
  transition: all .25s ease; font-weight: 700;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
  color: #62e8ff !important; background: rgba(49,190,255,.10);
  box-shadow: inset 0 -3px 0 #55e6ff, 0 0 18px rgba(60,210,255,.14);
}
div[data-testid="stTabs"] button:hover { color: white; background: rgba(72,185,255,.10); }
div[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(20,43,75,.88), rgba(12,22,44,.88));
  border: 1px solid var(--line); border-radius: 17px; padding: 18px 20px;
  box-shadow: 0 10px 30px rgba(0,0,0,.18), inset 0 1px rgba(255,255,255,.05);
  transition: transform .25s ease, box-shadow .25s ease;
}
div[data-testid="stMetric"]:hover {
  transform: translateY(-4px); box-shadow: 0 12px 34px rgba(0,190,255,.16);
}
[data-testid="stMetricValue"] { color: #66eaff !important; font-weight: 800; }
[data-testid="stMetricLabel"] { color: #a9c6df !important; }
.stButton > button {
  border: 1px solid rgba(86,220,255,.55); border-radius: 12px;
  color: #effcff; font-weight: 700; letter-spacing: .02em;
  background: linear-gradient(110deg, #087da5, #5542a8, #087da5);
  background-size: 220% 100%;
  box-shadow: 0 5px 20px rgba(0,174,255,.18);
  transition: transform .2s ease, box-shadow .2s ease, background-position .5s ease;
}
.stButton > button:hover {
  transform: translateY(-2px); background-position: 100% 0;
  box-shadow: 0 8px 28px rgba(54,207,255,.32); border-color: #7beeff;
}
.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-baseweb="select"] > div, [data-testid="stFileUploader"] section {
  background: rgba(10,22,43,.78) !important; color: #eaf8ff !important;
  border: 1px solid rgba(104,190,235,.28) !important; border-radius: 12px !important;
}
[data-testid="stFileUploader"] section:hover { border-color: #55e6ff !important; }
[data-testid="stImage"] img {
  border-radius: 15px; border: 1px solid rgba(87,212,255,.28);
  box-shadow: 0 8px 28px rgba(0,0,0,.26);
  transition: transform .3s ease, box-shadow .3s ease;
}
[data-testid="stImage"] img:hover { transform: scale(1.012); box-shadow: 0 10px 32px rgba(40,195,255,.18); }
div[data-testid="stAlert"] { border-radius: 13px; border: 1px solid rgba(100,200,255,.22); }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid rgba(91,220,255,.20); border-radius: 14px; overflow: hidden;
}
hr { border-color: rgba(100,190,230,.20) !important; }
@keyframes titleGlow {
  from { text-shadow: 0 0 10px rgba(67,211,255,.25); }
  to { text-shadow: 0 0 25px rgba(67,211,255,.72), 0 0 42px rgba(139,92,246,.22); }
}
@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after { animation: none !important; transition: none !important; }
}
</style>
""", unsafe_allow_html=True)


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS fingerprints (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_code TEXT NOT NULL UNIQUE,
        display_name TEXT NOT NULL,
        template_json TEXT NOT NULL,
        quality REAL NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""")
    con.commit()
    return con

def read_image(uploaded):
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    if min(img.shape) < 80:
        raise ValueError("Image is too small. Please use an image at least 80 × 80 pixels.")
    return img

def enhance(img):
    # Contrast enhancement, conservative denoising, and an orientation bank.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(img)
    den = cv2.bilateralFilter(norm, 5, 35, 35)
    responses = []
    for angle in np.arange(0, np.pi, np.pi / 8):
        kernel = cv2.getGaborKernel((21, 21), 4.0, float(angle), 9.0, 0.55, 0, ktype=cv2.CV_32F)
        kernel /= (np.sum(np.abs(kernel)) + 1e-6)
        responses.append(cv2.filter2D(den, cv2.CV_32F, kernel))
    response = np.max(np.stack(responses, axis=0), axis=0)
    response = cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Blend with normalised source to avoid over-amplifying filter artefacts.
    out = cv2.addWeighted(norm, 0.55, response, 0.45, 0)
    return out

def binarize_and_skeleton(enhanced_img):
    # Adaptive threshold produces foreground ridges as white.
    binary = cv2.adaptiveThreshold(
        enhanced_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 21, 3
    )
    # Fingerprint ridges are commonly dark; invert if most foreground is black.
    if np.mean(binary) > 127:
        ridges = 255 - binary
    else:
        ridges = binary
    # Remove tiny isolated components.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ridges > 0).astype(np.uint8), 8)
    cleaned = np.zeros_like(ridges)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 8:
            cleaned[labels == i] = 255
    skel = skeletonize(cleaned > 0)
    return cleaned, skel

def crossing_number_minutiae(skel, max_points=180):
    # Crossing number on an 8-neighbourhood: 1=end, 3=bifurcation.
    a = skel.astype(np.uint8)
    h, w = a.shape
    points = []
    for y in range(2, h - 2):
        for x in range(2, w - 2):
            if a[y, x] == 0:
                continue
            p = [
                a[y-1, x], a[y-1, x+1], a[y, x+1], a[y+1, x+1],
                a[y+1, x], a[y+1, x-1], a[y, x-1], a[y-1, x-1],
                a[y-1, x]
            ]
            cn = sum(abs(int(p[i]) - int(p[i+1])) for i in range(8)) / 2.0
            typ = 1 if cn == 1 else (3 if cn == 3 else 0)
            if typ:
                # Estimate local orientation from a small skeleton neighbourhood.
                yy, xx = np.where(a[max(0,y-5):y+6, max(0,x-5):x+6] > 0)
                if len(xx) > 1:
                    gx = float(np.mean(xx) - 5)
                    gy = float(np.mean(yy) - 5)
                    theta = float(np.arctan2(gy, gx))
                else:
                    theta = 0.0
                points.append([float(x), float(y), theta, int(typ)])
    # Suppress nearby duplicate detections.
    kept = []
    for p in points:
        if all(np.hypot(p[0]-q[0], p[1]-q[1]) > 7 for q in kept):
            kept.append(p)
        if len(kept) >= max_points:
            break
    return kept

def process(img):
    enh = enhance(img)
    binary, skel = binarize_and_skeleton(enh)
    minutiae = crossing_number_minutiae(skel)
    foreground_ratio = float(np.mean(binary > 0))
    contrast = float(np.std(img))
    # Transparent heuristic for demonstration, not a certified biometric quality score.
    q = 100.0 * (0.45 * min(1.0, contrast / 55.0) +
                 0.35 * min(1.0, len(minutiae) / 35.0) +
                 0.20 * (1.0 if 0.08 < foreground_ratio < 0.75 else 0.25))
    q = float(np.clip(q, 0, 100))
    return enh, binary, skel, minutiae, q

def angle_delta(a, b):
    return abs((a - b + np.pi) % (2*np.pi) - np.pi)

def minutiae_match(query, candidate, tol=12.0, angle_tol=np.deg2rad(35)):
    # Rotation/translation hypotheses from same-type minutia pairs.
    if len(query) < 5 or len(candidate) < 5:
        return 0.0, 0
    q = np.asarray(query, dtype=float)
    c = np.asarray(candidate, dtype=float)
    hypotheses = []
    for qi in range(min(len(q), 100)):
        for ci in range(min(len(c), 100)):
            if int(q[qi,3]) != int(c[ci,3]):
                continue
            rot = c[ci,2] - q[qi,2]
            ca, sa = np.cos(rot), np.sin(rot)
            R = np.array([[ca, -sa], [sa, ca]])
            transformed = (q[:, :2] - q[qi, :2]) @ R.T + c[ci, :2]
            used = set()
            matches = 0
            for k, pt in enumerate(transformed):
                same = np.where(c[:,3] == q[k,3])[0]
                if len(same) == 0:
                    continue
                d = np.linalg.norm(c[same,:2] - pt, axis=1)
                jloc = int(np.argmin(d))
                j = int(same[jloc])
                if d[jloc] <= tol and j not in used:
                    if angle_delta(q[k,2] + rot, c[j,2]) <= angle_tol:
                        matches += 1
                        used.add(j)
            hypotheses.append(matches)
    best = max(hypotheses, default=0)
    score = 100.0 * best / max(1, min(len(q), len(c)))
    return float(min(score, 100.0)), int(best)

def draw_minutiae(img, minutiae):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x, y, theta, typ in minutiae:
        color = (0, 180, 0) if typ == 1 else (0, 80, 255)
        cv2.circle(vis, (int(x), int(y)), 3, color, 1)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

def save_record(code, name, minutiae, quality):
    con = db()
    try:
        con.execute(
            "INSERT INTO fingerprints(subject_code, display_name, template_json, quality) VALUES(?,?,?,?)",
            (code.strip(), name.strip(), json.dumps(minutiae), float(quality))
        )
        con.commit()
    finally:
        con.close()

def records():
    con = db()
    rows = con.execute("SELECT id, subject_code, display_name, template_json, quality, created_at FROM fingerprints ORDER BY id DESC").fetchall()
    con.close()
    return rows

def delete_record(record_id):
    con = db()
    con.execute("DELETE FROM fingerprints WHERE id=?", (int(record_id),))
    con.commit()
    con.close()

st.title("🖐️ IntelliFinger")
st.caption("Fingerprint image enhancement • minutiae extraction • local template matching")
st.warning("Academic prototype only. It is not a certified identity system. Enhancement cannot recreate ridge information that was never captured. Use only fingerprints you have permission to process.")

tab1, tab2, tab3 = st.tabs(["Process & Match", "Enroll Fingerprint", "Database"])

with tab1:
    st.subheader("Upload a query fingerprint")
    query_file = st.file_uploader("Choose fingerprint image", type=["png", "jpg", "jpeg", "bmp"], key="query")
    if query_file:
        try:
            img = read_image(query_file)
            enh, binary, skel, mins, quality = process(img)
            c1, c2 = st.columns(2)
            with c1:
                st.image(img, caption="Original image", use_container_width=True, clamp=True)
                st.image(enh, caption="Enhanced image", use_container_width=True, clamp=True)
            with c2:
                st.image((skel.astype(np.uint8)*255), caption="Ridge skeleton", use_container_width=True)
                st.image(draw_minutiae(img, mins), caption="Detected minutiae (green=endings, red=bifurcations)", use_container_width=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Quality estimate", f"{quality:.1f}/100")
            m2.metric("Detected minutiae", len(mins))
            m3.metric("Image size", f"{img.shape[1]} × {img.shape[0]}")
            st.caption("Quality estimate is a project-specific heuristic, not NFIQ 2 or a calibrated biometric quality score.")
            if quality < 25 or len(mins) < 5:
                st.error("Low-quality or feature-poor sample. Matching may be unreliable; capture a clearer image.")
            else:
                rows = records()
                if not rows:
                    st.info("No enrolled templates yet. Add records in the Enroll Fingerprint tab.")
                else:
                    if st.button("Search enrolled fingerprints", type="primary"):
                        ranked = []
                        for rid, code, name, template_json, qscore, created in rows:
                            templ = json.loads(template_json)
                            score, count = minutiae_match(mins, templ)
                            ranked.append((score, count, code, name, qscore))
                        ranked.sort(reverse=True)
                        best = ranked[0]
                        st.subheader("Matching result")
                        a, b, c = st.columns(3)
                        a.metric("Best similarity score", f"{best[0]:.1f}%")
                        b.metric("Consistent minutiae", best[1])
                        c.metric("Candidate", best[2])
                        # This threshold is a demo setting and must be calibrated on a held-out dataset.
                        threshold = st.slider("Demo match threshold", 10, 90, 45, 5)
                        if best[0] >= threshold and best[1] >= 5:
                            st.success(f"Possible match: {best[3]} ({best[2]}). This is not proof of identity.")
                        else:
                            st.error("No reliable match found at the selected demo threshold.")
                        st.write("Top candidates")
                        st.dataframe(
                            [{"Code": x[2], "Name": x[3], "Score": round(x[0],1), "Matched features": x[1]} for x in ranked[:5]],
                            use_container_width=True, hide_index=True
                        )
        except Exception as e:
            st.error(str(e))

with tab2:
    st.subheader("Enroll a fingerprint template")
    st.write("Create a local template from a fingerprint image. Use a subject code that does not reveal sensitive personal information.")
    enroll_file = st.file_uploader("Choose enrollment fingerprint", type=["png", "jpg", "jpeg", "bmp"], key="enroll")
    code = st.text_input("Subject code (unique)", placeholder="e.g. PERSON-001")
    name = st.text_input("Display label", placeholder="e.g. Test Subject 1")
    if enroll_file:
        try:
            img2 = read_image(enroll_file)
            enh2, binary2, skel2, mins2, q2 = process(img2)
            left, right = st.columns(2)
            left.image(enh2, caption="Enhanced enrollment image", use_container_width=True)
            right.image(draw_minutiae(img2, mins2), caption=f"Detected minutiae: {len(mins2)}", use_container_width=True)
            st.metric("Quality estimate", f"{q2:.1f}/100")
            if st.button("Save fingerprint template", type="primary"):
                if not code.strip() or not name.strip():
                    st.error("Enter both a subject code and display label.")
                elif q2 < 25 or len(mins2) < 5:
                    st.error("Image quality/features are too low for enrollment.")
                else:
                    try:
                        save_record(code, name, mins2, q2)
                        st.success("Template saved to the local SQLite database.")
                    except sqlite3.IntegrityError:
                        st.error("That subject code already exists. Use a unique code.")
        except Exception as e:
            st.error(str(e))

with tab3:
    st.subheader("Local fingerprint database")
    rows = records()
    if not rows:
        st.info("The database is empty.")
    else:
        st.dataframe(
            [{"ID": r[0], "Subject code": r[1], "Label": r[2], "Quality": round(r[4],1), "Created": r[5]} for r in rows],
            use_container_width=True, hide_index=True
        )
        ids = {f"{r[1]} — {r[2]} (record {r[0]})": r[0] for r in rows}
        chosen = st.selectbox("Select a record to delete", list(ids.keys()))
        if st.button("Delete selected template"):
            delete_record(ids[chosen])
            st.success("Record deleted.")
            st.rerun()

st.divider()
st.caption("Local prototype • Templates remain in fingerprints.db on this computer. Back up or delete the database responsibly.")
