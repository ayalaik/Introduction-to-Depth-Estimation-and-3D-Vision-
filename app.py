"""Interface Streamlit pour la démo KITTI Stereo 2015."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from main import KITTI, MODEL, OUT, predict

DEMO = "000122"
COLUMNS = {
    "object_id": "Région",
    "median_distance_m": "Distance (m)",
    "median_depth_m": "Profondeur Z (m)",
    "valid_depth_fraction": "Couverture (%)",
    "mask_pixels": "Pixels de la région",
}
st.set_page_config(page_title="Vision 3D · KITTI", page_icon="📐", layout="wide")

STYLE = """
<style>
.stApp {
    --vision-accent: #138478;
}
[data-testid="stMainBlockContainer"] {
    max-width: 1280px;
    padding-top: clamp(3.2rem, 5vw, 5rem);
}
[data-testid="stSidebar"] {
    border-right: 1px solid color-mix(in srgb, currentColor 12%, transparent);
}
.vision-heading {
    margin-bottom: 1.4rem;
    border-left: 4px solid var(--vision-accent);
    padding-left: 1.15rem;
}
.vision-heading h1 {
    font-size: clamp(2rem, 4vw, 3.7rem);
    line-height: 1.04;
    letter-spacing: -.055em;
    padding: 0;
    margin: .28rem 0 .55rem;
}
.vision-heading p {
    margin: 0;
    font-size: .94rem;
}
.vision-heading small {
    font-size: .78rem;
    font-weight: 650;
    letter-spacing: .1em;
    text-transform: uppercase;
}
[data-testid="stMetric"] {
    border-radius: 14px;
    padding: .8rem 1rem;
}
[data-testid="stImage"] img {
    border-radius: 10px;
}
[data-testid="stTabs"] [role="tab"] {
    font-weight: 600;
}
</style>
"""

DATASETS = {"training": "Scènes annotées", "testing": "Scènes de test KITTI"}


@st.cache_resource
def configure_cpu():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)


@st.cache_data(max_entries=8, show_spinner=False)
def run_scene(split, scene, model_revision):
    configure_cpu()
    with TemporaryDirectory(prefix="vision3d_") as temporary:
        folder = Path(temporary)
        predict(scene, split, destination=folder)
        return {
            "annotated": (folder / "annotated.png").read_bytes(),
            "mask": (folder / "foreground.png").read_bytes(),
            "depth": np.load(folder / "depth_m.npy"),
            "disparity": np.load(folder / "disparity.npy"),
            "csv": (folder / "objects.csv").read_bytes(),
            "objects": pd.read_csv(folder / "objects.csv"),
        }


def heatmap(values, valid):
    if not valid.any():
        return np.zeros((*values.shape, 3), dtype=np.uint8), 0.0, 0.0
    low, high = map(float, np.percentile(values[valid], [2, 98]))
    scaled = np.zeros(values.shape, dtype=np.uint8)
    scaled[valid] = np.clip((values[valid] - low) * 255 / max(high - low, 1e-6), 0, 255)
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return rgb, low, high


def show_map(values, unit, label):
    colored, low, high = heatmap(values, np.isfinite(values) & (values > 0))
    st.image(colored, width="stretch")
    if high <= 0:
        st.caption("Aucun pixel valide.")
        return
    gradient = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    legend = cv2.cvtColor(cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    scale, note = st.columns([1, 2])
    with scale:
        st.image(legend, width="stretch")
        st.caption(f"{low:.1f} → {high:.1f} {unit}")
    note.caption(f"{label}. L’échelle va du 2e au 98e percentile. Les pixels noirs sont invalides.")


def main():
    st.html(STYLE)
    st.html("""
        <header class="vision-heading">
            <small>KITTI Stereo 2015</small>
            <h1>Vision 3D</h1>
            <p>Estimation de profondeur et distances aux objets</p>
        </header>
    """)
    if not MODEL.is_file():
        st.error("Poids introuvables. Depuis le projet, exécutez main.py train avant de lancer l’interface.")
        st.stop()

    with st.sidebar:
        st.header("Scène à analyser")
        split = st.selectbox("Dossier KITTI", ("training", "testing"), format_func=DATASETS.get)
        folder = KITTI / split
        scenes = sorted(
            path.stem.removesuffix("_10")
            for path in (folder / "image_2").glob("*_10.png")
            if (folder / "image_3" / path.name).is_file()
            and (folder / "calib_cam_to_cam" / f"{path.stem.removesuffix('_10')}.txt").is_file()
        )
        if not scenes:
            st.error(f"Aucune paire calibrée dans {folder}.")
            st.stop()
        scene = st.selectbox("Identifiant", scenes, index=scenes.index(DEMO) if DEMO in scenes else 0)
        launch = st.button("Analyser la scène", type="primary", width="stretch")
        st.caption("Le CNN repère le premier plan. Chaque boîte représente une région du masque prédit.")

    result_tab, metrics_tab = st.tabs(["Analyse de scène", "Évaluation du modèle"])
    with result_tab:
        if launch or "selection" not in st.session_state:
            st.session_state.selection = (split, scene)
        active_split, active_scene = st.session_state.selection
        if (split, scene) != (active_split, active_scene):
            st.info("Cliquez sur « Analyser la scène » pour appliquer votre sélection.")
        active_folder = KITTI / active_split
        with st.spinner(f"Analyse de la scène {active_scene} sur CPU…"):
            try:
                result = run_scene(active_split, active_scene, MODEL.stat().st_mtime_ns)
            except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
                st.error(f"Impossible d’analyser la scène {active_scene}.")
                st.caption(str(error))
                return

        st.subheader(f"Scène {active_scene}")
        st.caption(DATASETS[active_split])
        objects = result["objects"]
        distances = objects["median_distance_m"].dropna()
        first, second, third = st.columns(3)
        first.metric("Régions détectées", len(objects), border=True)
        second.metric("Distances estimées", len(distances), border=True)
        third.metric("Région la plus proche", f"{distances.min():.1f} m" if len(distances) else "—", border=True)
        annotated, stereo, maps = st.tabs(["Image annotée", "Paire stéréo", "Cartes"])
        with annotated:
            st.image(result["annotated"], width="stretch")
            st.caption("Les numéros sur l’image correspondent aux régions du tableau.")
        with stereo:
            left, right = st.columns(2)
            left.image(str(active_folder / "image_2" / f"{active_scene}_10.png"), caption="Caméra gauche")
            right.image(str(active_folder / "image_3" / f"{active_scene}_10.png"), caption="Caméra droite")
        with maps:
            view = st.radio("Carte à afficher", ("Profondeur", "Disparité", "Masque"), horizontal=True)
            if view == "Profondeur":
                show_map(result["depth"], "m", "Profondeur axiale")
            elif view == "Disparité":
                show_map(result["disparity"], "px", "Disparité")
            else:
                st.image(result["mask"], caption="Masque du premier plan", width="stretch")

        heading, action = st.columns([3, 1], vertical_alignment="center")
        heading.subheader("Distances par région")
        if objects.empty:
            st.info("Aucune région détectée.")
        else:
            action.download_button("Télécharger le CSV", result["csv"],
                                   f"distances_{active_split}_{active_scene}.csv", "text/csv", width="stretch")
            table = objects[list(COLUMNS)].sort_values("median_distance_m").copy()
            table["valid_depth_fraction"] = 100 * table["valid_depth_fraction"]
            st.dataframe(
                table.rename(columns=COLUMNS),
                hide_index=True,
                width="stretch",
                column_config={
                    "Distance (m)": st.column_config.NumberColumn(format="%.2f"),
                    "Profondeur Z (m)": st.column_config.NumberColumn(format="%.2f"),
                    "Couverture (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.1f%%",
                    ),
                },
            )
            st.caption("Les distances sont triées de la plus proche à la plus éloignée. Une cellule vide indique une couverture insuffisante.")


    with metrics_tab:
        train_path = OUT / "training_report.json"
        depth_path = OUT / "depth_report.json"
        if train_path.is_file():
            report = json.loads(train_path.read_text())
            scores = report["test_metrics"]
            st.subheader("Segmentation du premier plan")
            st.caption(f"{len(report['test'])} scènes de test interne · Époque retenue : {report['best_epoch']}")
            for column, (name, key) in zip(st.columns(3), (("IoU", "iou"), ("Précision", "precision"), ("Rappel", "recall"))):
                column.metric(name, f"{scores[key]:.1%}", border=True)
        if depth_path.is_file():
            scores = json.loads(depth_path.read_text())
            st.subheader("Profondeur sur les pixels de test")
            st.caption(f"{scores['scenes']} scènes · Comparaison avec la disparité de référence KITTI")
            for column, (name, value) in zip(st.columns(3), (
                ("MAE", f"{scores['mae_m']:.2f} m"),
                ("RMSE", f"{scores['rmse_m']:.2f} m"),
                ("Couverture", f"{scores['coverage']:.1%}"),
            )):
                column.metric(name, value, border=True)
        if not train_path.is_file() and not depth_path.is_file():
            st.info("Aucun rapport d’évaluation disponible.")


main()
