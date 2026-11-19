"""Classify known parcel footprints with multi-season optical features."""

import argparse
import hashlib
import json
import warnings
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen
from zlib import crc32

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
SEED = 2209
LABELS = (
    "Background", "Meadow", "Soft winter wheat", "Corn", "Winter barley", "Winter rapeseed",
    "Spring barley", "Sunflower", "Grapevine", "Beet", "Winter triticale", "Winter durum wheat",
    "Fruits, vegetables, flowers", "Potatoes", "Leguminous fodder", "Soybeans", "Orchard", "Mixed cereal",
    "Sorghum", "Void",
)
BANDS = ("red", "nir", "swir", "ndvi", "ndmi")
DATES = {
    "winter": (20190101, 20190401), "spring": (20190401, 20190701), "summer": (20190701, 20191001),
}
AREA_PER_PIXEL_HA = 0.01
RAW = HERE / "data" / "raw"


def stream_asset(name, input_dir, manifest):
    path = input_dir / name
    expected = manifest["members_crc32"][name]
    if not path.exists():
        group = name.split("_", 1)[0]
        group = {"S2": "DATA_S2", "TARGET": "ANNOTATIONS", "INSTANCES": "INSTANCE_ANNOTATIONS"}[group]
        url = f"{manifest['mirror']}/{group}/{name}"
        with urlopen(url, timeout=90) as response:
            content = response.read(30_000_001)
        if f"{crc32(content):08x}" != expected:
            raise ValueError(f"Unexpected checksum for {name}.")
        stage = path.with_suffix(".part")
        stage.write_bytes(content)
        stage.replace(path)
    with path.open("rb") as file:
        digest = 0
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest = crc32(chunk, digest)
    if f"{digest:08x}" != expected:
        raise ValueError(f"Unexpected checksum for {name}.")
    instance_sha = manifest["instance_members_mirror_sha256"].get(name)
    if instance_sha and hashlib.sha256(path.read_bytes()).hexdigest() != instance_sha:
        raise ValueError(f"Unexpected mirror checksum for {name}.")
    return np.load(path, allow_pickle=False)


def spectral(series):
    red, nir, swir = np.moveaxis(series[:, [2, 6, 8]], 1, 0).astype(np.float32) / 10_000
    valid = (red > 0) & (nir > 0) & (swir > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        data = np.stack([red, nir, swir, (nir - red) / (nir + red), (nir - swir) / (nir + swir)], axis=1)
    return np.where(valid[:, None], data, np.nan)


def patch_rows(record, series, labels, instances):
    dates = np.array([record["dates"][str(k)] for k in range(len(series))])
    if series.shape != (len(dates), 10, 128, 128) or labels.shape != (128, 128) or instances.shape != labels.shape:
        raise ValueError("PASTIS patch shape differs from the expected format.")
    metadata = {"patch": record["id"], "fold": record["fold"], "split": record["split"]}
    data = spectral(series)
    spring_positions = np.flatnonzero((dates >= 20190401) & (dates < 20190701))
    if not len(spring_positions):
        raise ValueError("Missing spring acquisitions.")
    single = spring_positions[np.argmin(abs(
        pd.to_datetime(dates[spring_positions].astype(str), format="%Y%m%d") - pd.Timestamp("2019-06-01")
    ))]
    frames = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        for parcel in np.unique(instances[instances > 0]):
            mask = (instances == parcel) & (labels > 0) & (labels < 19)
            if mask.sum() < 4 or np.unique(labels[mask]).size != 1:
                continue
            values = np.nanmedian(data[:, :, mask], axis=2)
            row = metadata | {
                "id": int(parcel), "truth": int(labels[mask][0]), "count": int(mask.sum()),
            }
            for band, value in zip(BANDS, values[single], strict=True):
                row[f"single_{band}"] = value
            for season, (start, stop) in DATES.items():
                subset = values[(dates >= start) & (dates < stop)]
                for band, value in zip(BANDS, np.nanmedian(subset, axis=0), strict=True):
                    row[f"{season}_{band}"] = value
            frames.append(row)
    return frames


def classes_for(train):
    count = train.truth.value_counts()
    return sorted(count[count >= 5].index.to_list())


def require_disjoint_patches(records):
    for a, b in combinations(records, 2):
        u, v = a["bounds"], b["bounds"]
        if min(u[2], v[2]) > max(u[0], v[0]) and min(u[3], v[3]) > max(u[1], v[1]):
            raise ValueError(f"Patch bounds overlap: {a['id']} and {b['id']}.")


def render(test, selected, models, importance, labels, target):
    figures = HERE / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    label_names = [LABELS[c] for c in labels]
    y = test.truth

    def save(fig, name):
        fig.text(.02, .015, "Source: PASTIS optical subset · Sainte Fare Garnot & Landrieu", fontsize=8)
        fig.tight_layout(rect=(0, .045, 1, .94))
        fig.savefig(figures / f"{name}.png", dpi=165, facecolor="#f8faf9")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.9))
    ax.barh(list(models), [row["test_macro_f1"] for row in models.values()], color="#137963")
    ax.set(xlabel="Test macro-F1", xlim=(0, 1), title="Performance on two unseen spatial folds")
    save(fig, "spatial-model-comparison")

    fig, ax = plt.subplots(figsize=(9, 8.3))
    ConfusionMatrixDisplay(
        confusion_matrix(y, selected, labels=labels, normalize="true"), display_labels=label_names,
    ).plot(ax=ax, xticks_rotation="vertical", values_format=".2f", colorbar=False, cmap="Blues")
    ax.set_title("Parcel error rates on the spatial holdout")
    save(fig, "parcel-confusion")

    fig, ax = plt.subplots(figsize=(8, 5.1))
    for label in y.value_counts().head(5).index:
        subset = test[test.truth == label]
        ax.plot(DATES.keys(), [subset[f"{season}_ndvi"].median() for season in DATES],
                "o-", label=f"{LABELS[label]} (n={len(subset)})")
    ax.legend()
    ax.set(ylabel="Median parcel NDVI (unitless)", title="Seasonal spectral signatures on held-out parcels")
    save(fig, "temporal-signatures")

    fig, ax = plt.subplots(figsize=(8, 5.0))
    top = importance.head(10).iloc[::-1]
    ax.barh(top.index, top, color="#137963")
    ax.set(xlabel="Mean absolute SHAP value across parcels and classes", title="Multi-season random forest drivers")
    save(fig, "forest-shap")

    area_obs = test.groupby("truth")["count"].sum().reindex(labels, fill_value=0) * AREA_PER_PIXEL_HA
    area_pred = test.assign(prediction=selected).groupby("prediction")["count"].sum().reindex(labels, fill_value=0) * AREA_PER_PIXEL_HA
    fig, ax = plt.subplots(figsize=(9, 5.5))
    position = np.arange(len(labels))
    ax.barh(position - .18, area_obs, .36, label="Reference", color="#81989e")
    ax.barh(position + .18, area_pred, .36, label="Predicted", color="#137963")
    ax.set(yticks=position, yticklabels=label_names, xlabel="Nominal area within scored parcel fragments (ha)",
           title="Area totals from labeled crop footprints")
    ax.legend()
    save(fig, "class-area")

    patch = int(test.patch.min())
    actual = np.full(target[0].shape, np.nan)
    predicted = actual.copy()
    for row, guess in zip(test.itertuples(), selected, strict=True):
        if row.patch == patch:
            pixels = (target[1] == row.id) & (target[0] == row.truth)
            actual[pixels] = row.truth
            predicted[pixels] = guess
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5))
    for ax, data, title in zip(axes, (actual, predicted, np.where(np.isfinite(actual), actual != predicted, np.nan)),
                               ("Reference", "Predicted", "Errors"), strict=True):
        ax.set_facecolor("#e2e8e4")
        img = ax.imshow(data, cmap="magma" if title == "Errors" else "tab20", vmin=0, vmax=1 if title == "Errors" else 19)
        ax.set(title=title, xlabel="X pixel", ylabel="Y pixel")
        fig.colorbar(img, ax=ax, shrink=.6)
    fig.suptitle(f"Crop classes and disagreements · held-out patch {patch}", weight="bold")
    save(fig, "spatial-error-map")
    return {LABELS[k]: {"reference_ha": float(area_obs[k]), "predicted_ha": float(area_pred[k])} for k in labels}


def run(input_dir):
    from lightgbm import LGBMClassifier
    import shap

    manifest = json.loads((HERE / "data" / "source-manifest.json").read_text(encoding="utf-8"))
    require_disjoint_patches(manifest["records"])
    RAW.mkdir(parents=True, exist_ok=True)
    observations, annotations = [], {}
    for record in manifest["records"]:
        patch = record["id"]
        s2, target = f"S2_{patch}.npy", f"TARGET_{patch}.npy"
        series = stream_asset(s2, input_dir if (input_dir / s2).exists() else RAW, manifest)
        labels = stream_asset(target, input_dir if (input_dir / target).exists() else RAW, manifest)[0]
        instances = stream_asset(f"INSTANCES_{patch}.npy", RAW, manifest)
        annotations[patch] = (labels, instances)
        observations.extend(patch_rows(record, series, labels, instances))
    table = pd.DataFrame(observations)
    train = table[table.split == "train"]
    labels = classes_for(train)
    supported = table[table.truth.isin(labels)]
    train = supported[supported.split == "train"]
    validation = supported[supported.split == "validation"]
    test = supported[supported.split == "test"]
    single = [f"single_{band}" for band in BANDS]
    multi = [f"{season}_{band}" for season in DATES for band in BANDS]
    forest = lambda: RandomForestClassifier(n_estimators=220, min_samples_leaf=3, random_state=SEED, n_jobs=2, class_weight="balanced")
    candidates = {
        "Majority class": (DummyClassifier(strategy="most_frequent"), single),
        "Single-date forest": (forest(), single),
        "Multi-season forest": (forest(), multi),
        "LightGBM": (LGBMClassifier(
            n_estimators=130, max_depth=5, learning_rate=.06, random_state=SEED, n_jobs=2,
            class_weight="balanced", verbosity=-1,
        ), multi),
    }
    report, predictions = {}, {}
    for key, (model, fields) in candidates.items():
        model.fit(train[fields], train.truth)
        guess = predictions[key] = model.predict(test[fields])
        val_labels = sorted(validation.truth.unique())
        observed_labels = sorted(test.truth.unique())
        report[key] = {
            "validation_macro_f1": float(f1_score(
                validation.truth, model.predict(validation[fields]), labels=val_labels, average="macro", zero_division=0,
            )),
            "test_macro_f1": float(f1_score(test.truth, guess, labels=observed_labels, average="macro", zero_division=0)),
            "test_accuracy": float(accuracy_score(test.truth, guess)),
        }
    selected = max(report, key=lambda key: report[key]["validation_macro_f1"])
    guess = predictions[selected]
    forest_model = candidates["Multi-season forest"][0]
    sample = test[multi].sample(min(160, len(test)), random_state=SEED)
    explanation = shap.TreeExplainer(forest_model)(sample, check_additivity=False)
    importance = pd.Series(np.abs(explanation.values).mean(axis=(0, 2)), index=multi).sort_values(ascending=False)
    area = render(test, guess, report, importance, labels, annotations[int(test.patch.min())])
    metrics = {
        "patches": len(manifest["records"]), "parcels_all": int(len(table)),
        "splits": {name: int(len(part)) for name, part in (
            ("train", train), ("validation", validation), ("test", test),
        )},
        "excluded_test_fragments": int((table.split == "test").sum() - len(test)),
        "classes": {str(k): LABELS[k] for k in labels}, "models": report,
        "selected_on_validation": selected, "heldout_area": area,
        "heldout_class_metrics": classification_report(
            test.truth, guess, labels=labels, target_names=[LABELS[label] for label in labels],
            output_dict=True, zero_division=0,
        ),
        "shap_importance_forest": importance.to_dict(),
    }
    out = HERE / "reports"
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    with threadpool_limits(limits=2):
        run(parser.parse_args().input)
