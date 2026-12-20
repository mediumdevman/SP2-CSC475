from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import re

import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJ_ROOT / "Librosa"))
sys.path.append(str(PROJ_ROOT / "Song"))

from extract_features import extract_features
from song_scorer import song_to_vector_and_embedding

AXES = ("warmth", "happiness", "energy")
LIBROSA_FEATURE_KEYS = (
    "tempo_bpm",
    "loudness_db",
    "onset_rate",
    "brightness_hz",
    "low_mid_ratio",
    "noisiness",
    "mode",
    "mode_strength",
)
LABEL_TO_SCORE = {"low": 0.0, "mid": 0.5, "high": 1.0}


def build_feature_row(audio_path, include_vibe_scores=False, prompt_embeds=None):
    """
    Build a 1D feature vector combining:
      1. Librosa acoustic features (from extract_features.py)
      2. CLAP song embedding (from song_scorer.py)
      3. Optional zero-shot vibe_vector scores (warmth, happiness, energy)
    Returns (features, vibe_vector, librosa_dict).
    """
    librosa_dict = extract_features(audio_path)
    librosa_vec = np.array(
        [float(librosa_dict[k]) for k in LIBROSA_FEATURE_KEYS],
        dtype=np.float64,
    )

    vibe_vector, clap_embedding = song_to_vector_and_embedding(
        str(audio_path), prompt_embeds=prompt_embeds
    )
    clap_vec = np.asarray(clap_embedding, dtype=np.float64).ravel()

    parts = [librosa_vec, clap_vec]
    if include_vibe_scores:
        vibe_vec = np.array(
            [float(vibe_vector[ax]) for ax in AXES],
            dtype=np.float64,
        )
        parts.append(vibe_vec)

    return np.concatenate(parts, axis=0), vibe_vector, librosa_dict


def load_labeled_dataset(csv_path, audio_root="", include_vibe_scores=False):
    """
    Load labeled_test_songs.csv and extract Model C features for each track.
    Maps Low -> 0.0, Mid -> 0.5, High -> 1.0 for Ridge regression, and keeps
    normalized Low/Mid/High strings for RandomForestClassifier.
    """
    df = pd.read_csv(csv_path)
    root = Path(audio_root) if audio_root else Path(".")

    X_rows = []
    valid_indices = []
    y_reg = {ax: [] for ax in AXES}
    y_cls = {ax: [] for ax in AXES}

    for idx, row in df.iterrows():
        rel_path = str(row["FILE_PATH"]).strip()
        audio_path = root / rel_path
        if not audio_path.exists():
            print(f"Skipping missing audio file: {audio_path}")
            continue

        feats, _, _ = build_feature_row(audio_path, include_vibe_scores=include_vibe_scores)
        X_rows.append(feats)
        valid_indices.append(idx)

        for ax in AXES:
            col = ax.upper()
            raw_label = str(row[col]).strip().lower()
            if raw_label not in LABEL_TO_SCORE:
                raise ValueError(f"Unexpected label '{row[col]}' in column {col} for row {idx}")
            y_reg[ax].append(LABEL_TO_SCORE[raw_label])
            y_cls[ax].append(raw_label.capitalize())

    if not X_rows:
        raise FileNotFoundError(
            f"No audio files found under '{root}' for paths in {csv_path}."
        )

    X = np.vstack(X_rows)
    y_reg_arr = {ax: np.array(vals, dtype=np.float64) for ax, vals in y_reg.items()}
    y_cls_arr = {ax: np.array(vals, dtype=object) for ax, vals in y_cls.items()}
    return X, y_reg_arr, y_cls_arr, df.loc[valid_indices].reset_index(drop=True)


class ModelC:
    """
    Model C: Librosa features + CLAP embeddings (+ optional CLAP vector scores)
    trained per axis (warmth, happiness, energy) using Ridge regression and
    RandomForestClassifier.
    """

    def __init__(
        self,
        ridge_alpha: float = 200.0,
        rf_n_estimators: int = 200,
        rf_max_depth=None,
        include_vibe_scores: bool = False,
        random_state: int = 42,
    ):
        self.ridge_alpha = ridge_alpha
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.include_vibe_scores = include_vibe_scores
        self.random_state = random_state

        self.ridge_models = {}
        self.rf_models = {}

    def _make_ridge(self):
        return Pipeline([("scaler", StandardScaler()),("ridge", Ridge(alpha=self.ridge_alpha))])

    def _make_rf(self):
        return RandomForestClassifier(n_estimators=self.rf_n_estimators,
                                    max_depth=self.rf_max_depth,
                                    random_state=self.random_state,
                                    n_jobs=-1)

    def fit(self, X: np.ndarray, y_reg: dict, y_cls: dict):
        for ax in AXES:
            ridge = self._make_ridge()
            ridge.fit(X, np.asarray(y_reg[ax], dtype=np.float64))
            self.ridge_models[ax] = ridge

            rf = self._make_rf()
            rf.fit(X, np.asarray(y_cls[ax]))
            self.rf_models[ax] = rf
        return self

    def predict_features(self, X: np.ndarray):
        X_2d = np.atleast_2d(np.asarray(X, dtype=np.float64))
        ridge_scores = {}
        rf_classes = {}
        rf_probs = {}

        for ax in AXES:
            raw_pred = self.ridge_models[ax].predict(X_2d)
            ridge_scores[ax] = np.clip(raw_pred, 0.0, 1.0)
            rf_classes[ax] = self.rf_models[ax].predict(X_2d)
            rf_probs[ax] = self.rf_models[ax].predict_proba(X_2d)

        return {"ridge_score": ridge_scores,
            "rf_class": rf_classes,
            "rf_probabilities": rf_probs}

    def score_song(self, audio_path, prompt_embeds=None):
        feats, vibe_vector, _ = build_feature_row(audio_path,
                                        include_vibe_scores=self.include_vibe_scores,
                                        prompt_embeds=prompt_embeds)
        preds = self.predict_features(feats)

        # Return a 0-1 dict {"warmth": ..., "happiness": ..., "energy": ...}
        ridge_vector = {ax: float(preds["ridge_score"][ax][0]) for ax in AXES}
        rf_class_vector = {ax: str(preds["rf_class"][ax][0]) for ax in AXES}

        return {"ridge_vector": ridge_vector,
            "rf_class": rf_class_vector,
            "clap_zero_shot_vector": vibe_vector}

"""K-fold CV for Ridge regression and Stratified K-fold CV for Random Forest."""
def evaluate_cv(X: np.ndarray, y_reg: dict, y_cls: dict, n_splits: int = 5, random_state: int = 42, model_kwargs=None):
    
    model_kwargs = model_kwargs or {}
    summary = {}

    for ax in AXES:
        # 1. Ridge regression: standard shuffled K-fold
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        reg_true, reg_pred = [], []

        for train_idx, test_idx in kf.split(X):
            m = ModelC(**model_kwargs)
            m.fit(
                X[train_idx],
                {k: v[train_idx] for k, v in y_reg.items()},
                {k: v[train_idx] for k, v in y_cls.items()},
            )
            out = m.predict_features(X[test_idx])
            reg_true.extend(y_reg[ax][test_idx])
            reg_pred.extend(out["ridge_score"][ax])

        # 2. Random Forest: Stratified K-fold (preserves Low/Mid/High ratio)
        y_cls_ax = y_cls[ax]
        _, counts = np.unique(y_cls_ax, return_counts=True)
        safe_splits = min(n_splits, int(counts.min()))

        if safe_splits >= 2:
            skf = StratifiedKFold(
                n_splits=safe_splits, shuffle=True, random_state=random_state
            )
            splitter = skf.split(X, y_cls_ax)
        else:
            # Fallback if a class only has 1 sample
            splitter = kf.split(X)

        cls_true, cls_pred = [], []
        for train_idx, test_idx in splitter:
            m = ModelC(**model_kwargs)
            m.fit(
                X[train_idx],
                {k: v[train_idx] for k, v in y_reg.items()},
                {k: v[train_idx] for k, v in y_cls.items()},
            )
            out = m.predict_features(X[test_idx])
            cls_true.extend(y_cls_ax[test_idx])
            cls_pred.extend(out["rf_class"][ax])

        summary[ax] = {
            "ridge_mae": float(mean_absolute_error(reg_true, reg_pred)),
            "ridge_rmse": float(root_mean_squared_error(reg_true, reg_pred)),
            "rf_accuracy": float(accuracy_score(cls_true, cls_pred)),
        }

    return summary

def evaluate_sample_songs(model_c, sample_folder, output_path):
    sample_folder = Path(sample_folder)
    results = []

    def spaced(text):
        """Separate CamelCase artist and title names."""
        if " " in text:
            return text
        return re.sub(
            r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])",
            " ",
            text
        ).replace("Out Kast", "OutKast")

    def get_song_info(path):
        """Extract artist and title from the MP3 filename."""
        stem = path.stem

        if " - " in stem:
            artist, title = stem.split(" - ", 1)
        elif "-" in stem:
            artist, title = stem.split("-", 1)
        else:
            return "", spaced(stem)

        return spaced(artist.strip()), spaced(title.strip())

    for audio_path in sorted(sample_folder.glob("*.mp3")):
        print(f"Evaluating {audio_path.name}...")

        # Extract artist and title from filename
        artist, title = get_song_info(audio_path)

        # Get Model C predictions
        predictions = model_c.score_song(audio_path)

        results.append({
            "file_path": str(audio_path.resolve()),
            "artist": artist,
            "title": title,
            "warmth": predictions["ridge_vector"]["warmth"],
            "happiness": predictions["ridge_vector"]["happiness"],
            "energy": predictions["ridge_vector"]["energy"]
        })

    # Create DataFrame with the exact column order expected by demo.py
    columns = [
        "file_path",
        "artist",
        "title",
        "warmth",
        "happiness",
        "energy"
    ]

    results_df = pd.DataFrame(results, columns=columns)

    # Save CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print(f"\nSaved Model C scores to {output_path}")

    return results_df

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    return results_df

if __name__ == "__main__":
    CSV_PATH = PROJ_ROOT / "Model_C" / "labeled_test_songs.csv"
    #point to MTG-Jamendo dataset outside of repository
    AUDIO_ROOT = PROJ_ROOT.parent / "mtg_dataset" 

    if AUDIO_ROOT.exists() and CSV_PATH.exists():
        X, y_reg, y_cls, valid_df = load_labeled_dataset(CSV_PATH, audio_root=AUDIO_ROOT, include_vibe_scores=False)
        print(f"Loaded {len(valid_df)} tracks with feature matrix shape {X.shape}")

        if len(valid_df) >= 5:
            #alphas = [20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
            alphas = [200.0]
            for alpha in alphas:
                print(f"\nEvaluating Model C with ridge_alpha={alpha}...")
                metrics = evaluate_cv(X, y_reg, y_cls, n_splits=5, model_kwargs={"ridge_alpha": alpha})
                for ax, m in metrics.items():
                    print(f"{ax:10s} -> Ridge MAE: {m['ridge_mae']:.3f}, "
                        f"RMSE: {m['ridge_rmse']:.3f}, RF Acc: {m['rf_accuracy']:.2f}")

        model_c = ModelC(ridge_alpha=200.0, include_vibe_scores=False).fit(X, y_reg, y_cls)

        #evaluate_sample_songs(model_c, sample_folder=PROJ_ROOT / "Samples",
        #                    output_path=PROJ_ROOT / "Evaluation" / "demo_song_scores_c.csv")
        
        sample_path = PROJ_ROOT / "Song" / "Pharrell_Williams-Happy.mp3"
        print(f"\nSample prediction({sample_path}):", model_c.score_song(sample_path))
        
        sample_path = PROJ_ROOT / "Song" / "Radiohead-How_to_Disappear_Completely.mp3"
        print(f"\nSample prediction({sample_path}):", model_c.score_song(sample_path))

    else:
        print("Set AUDIO_ROOT to your MTG-Jamendo audio directory (e.g. '02/12102.mp3') "
            "and run this script to train and evaluate Model C.")