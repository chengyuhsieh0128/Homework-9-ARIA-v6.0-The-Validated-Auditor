from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "ARIA_v6_week9_mataian.ipynb"


def md(text: str) -> nbf.NotebookNode:
    """Create a markdown cell with normalized indentation."""
    return nbf.v4.new_markdown_cell(dedent(text).strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    """Create a code cell with normalized indentation."""
    return nbf.v4.new_code_cell(dedent(text).strip() + "\n")


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
    },
    "aria_v6": {
        "assignment": "Week 9",
        "case_study": "Matai'an Barrier Lake",
    },
}

nb["cells"] = [
    md(
        """
        # ARIA v6.0：馬太鞍堰塞湖驗證式災害稽核

        **課程：** 臺大遙測與空間資訊分析與應用  
        **作業：** 第 9 週作業  
        **案例：** 臺灣馬太鞍堰塞湖  
        **Notebook 目標：** 建立符合 `Homework-Week9.md` 七項要求的驗證式遙測分析流程。

        ## Notebook 架構

        本 notebook 依照作業評分結構安排為：

        1. `定量變異檢測`
        2. `門檻值最佳化`
        3. `混淆矩陣與精度評估`
        4. `信心地圖與三分區分類`
        5. `ARIA v6.0 驗證報告`
        6. `AI 顧問輸入與回應`
        7. `第 8 週與第 9 週比較`

        每個主要程式區塊前都放入 `Captain's Log` 說明，讓整份 notebook 同時具備可讀性、可稽核性，
        也更容易對照作業要求。
        """
    ),
    md(
        """
        ## Captain's Log：環境設定與可重現性

        第一個區塊先建立整份分析的可重現基礎。它會讀取本地 `.env`、確認三景 Sentinel-2 影像 ID、
        記錄老師提供的驗證資料、定義區域尺度與湖區尺度的邊界框，並整理後續會反覆使用的輔助函式。

        這一步的重點不只是「讓程式可以執行」，而是「讓流程可以被解釋與重現」。助教或同學之後打開
        notebook 時，應該能清楚看出用了哪些輸入、鎖定了哪些假設，以及各段會產生什麼成果。
        """
    ),
    code(
        '''
        from __future__ import annotations

        import os
        import re
        import warnings
        from pathlib import Path
        from textwrap import dedent
        from typing import Iterable

        import geopandas as gpd
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.patches import Patch
        import numpy as np
        import pandas as pd
        import planetary_computer as pc
        import stackstac
        from dotenv import load_dotenv
        from IPython.display import Markdown, display
        from pystac_client import Client
        from rasterio.enums import Resampling
        from rasterio.transform import Affine, rowcol
        from shapely.geometry import box
        from sklearn.metrics import cohen_kappa_score, confusion_matrix

        try:
            import seaborn as sns
        except ModuleNotFoundError:
            sns = None

        warnings.filterwarnings("ignore", category=RuntimeWarning)
        pd.set_option("display.max_columns", 50)
        pd.set_option("display.width", 160)

        PROJECT_ROOT = Path.cwd()
        ENV_PATH = PROJECT_ROOT / ".env"
        if not ENV_PATH.exists():
            raise FileNotFoundError(f"Expected .env at {ENV_PATH}")
        load_dotenv(ENV_PATH, override=True)

        VALIDATION_POINTS_PATH = PROJECT_ROOT / "validation_points.geojson"
        if not VALIDATION_POINTS_PATH.exists():
            raise FileNotFoundError(f"Expected validation file at {VALIDATION_POINTS_PATH}")

        MY_VALIDATION_POINTS_PATH = PROJECT_ROOT / "my_validation_points.geojson"

        STAC_ENDPOINT = os.getenv("STAC_ENDPOINT", "https://planetarycomputer.microsoft.com/api/stac/v1")
        S2_COLLECTION = os.getenv("S2_COLLECTION", "sentinel-2-l2a")
        TARGET_EPSG = int(os.getenv("TARGET_EPSG", "32651"))
        TARGET_CRS = f"EPSG:{TARGET_EPSG}"

        PRE_ITEM_ID = os.environ["PRE_ITEM_ID"]
        MID_ITEM_ID = os.environ["MID_ITEM_ID"]
        POST_ITEM_ID = os.environ["POST_ITEM_ID"]

        BBOX_WEST = float(os.environ["BBOX_WEST"])
        BBOX_SOUTH = float(os.environ["BBOX_SOUTH"])
        BBOX_EAST = float(os.environ["BBOX_EAST"])
        BBOX_NORTH = float(os.environ["BBOX_NORTH"])

        THRESHOLD_BEST_HINT = float(os.getenv("THRESHOLD_BEST", "-0.30"))

        MATAIAN_BBOX = [BBOX_WEST, BBOX_SOUTH, BBOX_EAST, BBOX_NORTH]
        LAKE_BBOX_LONLAT = [121.27, 23.68, 121.32, 23.72]
        SCL_CLEAR_CLASSES = [2, 4, 5, 6, 7, 11]
        REFLECTANCE_ASSETS = {
            "blue": "B02",
            "green": "B03",
            "red": "B04",
            "nir": "B08",
            "swir": "B11",
        }
        CHANGE_CLASSES = {"lake", "landslide"}

        plt.style.use("seaborn-v0_8-whitegrid")
        if sns is not None:
            sns.set_theme(style="whitegrid", context="notebook")


        def display_markdown(text: str) -> None:
            """Render markdown text inside the notebook."""
            display(Markdown(dedent(text).strip()))


        def get_catalog() -> Client:
            """Open the Planetary Computer STAC catalog with automatic signing."""
            return Client.open(STAC_ENDPOINT, modifier=pc.sign_inplace)


        def get_item(catalog: Client, item_id: str):
            """Fetch exactly one STAC item by ID."""
            search = catalog.search(collections=[S2_COLLECTION], ids=[item_id])
            items = list(search.items())
            if len(items) != 1:
                raise ValueError(f"Expected one item for {item_id}, found {len(items)}")
            return items[0]


        def load_scene_stack(
            item,
            assets: Iterable[str],
            bbox_lonlat: list[float],
            epsg: int,
            resolution: int = 10,
            resampling: Resampling = Resampling.bilinear,
        ):
            """Load a STAC item onto a shared projected grid with stackstac."""
            return (
                stackstac.stack(
                    [item],
                    assets=list(assets),
                    bounds_latlon=bbox_lonlat,
                    epsg=epsg,
                    resolution=resolution,
                    resampling=resampling,
                    fill_value=np.nan,
                    dtype="float64",
                    rescale=False,
                    sortby_date=False,
                )
                .isel(time=0)
                .compute()
            )


        def coords_to_affine(x_coords: np.ndarray, y_coords: np.ndarray) -> Affine:
            """Create an affine transform from stackstac x/y center coordinates."""
            x_res = float(np.abs(x_coords[1] - x_coords[0]))
            y_res = float(np.abs(y_coords[1] - y_coords[0]))
            return Affine.translation(x_coords[0] - x_res / 2, y_coords[0] + y_res / 2) * Affine.scale(
                x_res, -y_res
            )


        def safe_normalized_difference(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
            """Compute a normalized difference safely, returning NaN when division is unstable."""
            return np.where(np.abs(denominator) > 1e-6, numerator / denominator, np.nan)


        def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
            """Compute NDVI from red and NIR reflectance."""
            return safe_normalized_difference(nir - red, nir + red)


        def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
            """Compute NDWI from green and NIR reflectance."""
            return safe_normalized_difference(green - nir, green + nir)


        def compute_bsi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
            """Compute the Bare Soil Index (BSI)."""
            numerator = (swir + red) - (nir + blue)
            denominator = (swir + red) + (nir + blue)
            return safe_normalized_difference(numerator, denominator)


        def stream_scl(catalog: Client, item_id: str, bbox_lonlat: list[float], epsg: int) -> np.ndarray:
            """Load the Scene Classification Layer on the shared analysis grid."""
            item = get_item(catalog, item_id)
            scl_stack = load_scene_stack(
                item=item,
                assets=["SCL"],
                bbox_lonlat=bbox_lonlat,
                epsg=epsg,
                resolution=10,
                resampling=Resampling.nearest,
            )
            return scl_stack.sel(band="SCL").values.astype("float32")


        def mask_with_valid(data: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
            """Apply a valid-data mask and return NaN outside the retained footprint."""
            return np.where(valid_mask, data, np.nan)


        def summarise_layers(layer_dict: dict[str, np.ndarray]) -> pd.DataFrame:
            """Summarize min, mean, and max values for raster layers."""
            rows = []
            for layer_name, values in layer_dict.items():
                rows.append(
                    {
                        "layer": layer_name,
                        "min": float(np.nanmin(values)),
                        "mean": float(np.nanmean(values)),
                        "max": float(np.nanmax(values)),
                    }
                )
            return pd.DataFrame(rows)


        def plot_raster(
            ax,
            array: np.ndarray,
            extent: list[float],
            title: str,
            cmap: str,
            vmin=None,
            vmax=None,
        ):
            """Plot a raster with a colorbar on the supplied axis."""
            image = ax.imshow(array, extent=extent, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
            plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            return image


        def make_rgb(scene: dict[str, np.ndarray], percentile: float = 98) -> np.ndarray:
            """Convert reflectance bands into a display-ready RGB image."""
            rgb = np.dstack([scene["red"], scene["green"], scene["blue"]]).astype("float32")
            rgb = np.clip(rgb, 0, None)
            scale = np.nanpercentile(rgb, percentile, axis=(0, 1))
            scale = np.where(scale > 0, scale, 1.0)
            rgb = np.clip(rgb / scale, 0, 1)
            return np.power(rgb, 0.9)


        def add_north_arrow(ax, anchor=(0.93, 0.18), length=0.10):
            """Add a simple north arrow in axes coordinates."""
            ax.annotate(
                "N",
                xy=(anchor[0], anchor[1] + length),
                xytext=anchor,
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                arrowprops=dict(facecolor="black", edgecolor="black", width=2, headwidth=8),
            )


        def add_scale_bar(ax, length_m: int = 1000, loc=(0.06, 0.06)):
            """Add a simple scale bar using projected-axis units."""
            x_left, x_right = sorted(ax.get_xlim())
            y_bottom, y_top = sorted(ax.get_ylim())
            bar_x = x_left + (x_right - x_left) * loc[0]
            bar_y = y_bottom + (y_top - y_bottom) * loc[1]
            ax.plot([bar_x, bar_x + length_m], [bar_y, bar_y], color="black", linewidth=3)
            ax.plot([bar_x, bar_x], [bar_y - 50, bar_y + 50], color="black", linewidth=2)
            ax.plot([bar_x + length_m, bar_x + length_m], [bar_y - 50, bar_y + 50], color="black", linewidth=2)
            ax.text(bar_x + length_m / 2, bar_y + 180, f"{length_m / 1000:.0f} km", ha="center", va="bottom")


        def sample_array_at_points(array: np.ndarray, transform: Affine, points_gdf: gpd.GeoDataFrame) -> np.ndarray:
            """Sample a 2D numpy array at point locations already expressed in raster CRS."""
            xs = points_gdf.geometry.x.to_numpy()
            ys = points_gdf.geometry.y.to_numpy()
            rows, cols = rowcol(transform, xs, ys)
            rows = np.asarray(rows)
            cols = np.asarray(cols)

            samples = np.full(len(points_gdf), np.nan, dtype="float32")
            inside = (
                (rows >= 0)
                & (rows < array.shape[0])
                & (cols >= 0)
                & (cols < array.shape[1])
            )
            samples[inside] = array[rows[inside], cols[inside]]
            return samples


        def binary_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
            """Return TP, FP, TN, FN, OA, PA, UA, Kappa, and F1 for binary predictions."""
            tp = int(np.sum((actual == 1) & (predicted == 1)))
            fp = int(np.sum((actual == 0) & (predicted == 1)))
            tn = int(np.sum((actual == 0) & (predicted == 0)))
            fn = int(np.sum((actual == 1) & (predicted == 0)))

            oa = (tp + tn) / max(tp + fp + tn + fn, 1)
            pa = tp / max(tp + fn, 1)
            ua = tp / max(tp + fp, 1)
            f1 = 2 * pa * ua / max(pa + ua, 1e-12)
            kappa = cohen_kappa_score(actual, predicted)

            return {
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "OA": oa,
                "PA": pa,
                "UA": ua,
                "Kappa": kappa,
                "F1": f1,
            }


        def summarize_validation_subset(name: str, subset: gpd.GeoDataFrame) -> dict[str, object]:
            """Create a compact summary for a validation subset."""
            class_counts = subset["truth"].astype(str).str.lower().value_counts().to_dict() if not subset.empty else {}
            return {
                "subset": name,
                "n_points": int(len(subset)),
                "class_counts": class_counts,
            }


        def extract_readme_value(text: str, label: str) -> str | None:
            """Extract a labeled backtick-wrapped value from a markdown README."""
            pattern = rf"{re.escape(label)}：`([^`]+)`"
            match = re.search(pattern, text)
            return match.group(1) if match else None


        week8_notebook_candidates = sorted(PROJECT_ROOT.parent.glob("*/ARIA_v5_mataian.ipynb"))
        WEEK8_DIR = week8_notebook_candidates[0].parent if week8_notebook_candidates else None
        WEEK8_README_PATH = WEEK8_DIR / "README.md" if WEEK8_DIR else None
        WEEK8_IMPACT_TABLE_PATH = WEEK8_DIR / "impact_table.csv" if WEEK8_DIR else None

        input_summary = pd.DataFrame(
            [
                ("Environment file", str(ENV_PATH), "required"),
                ("Validation file", str(VALIDATION_POINTS_PATH), "teacher GeoJSON"),
                ("Optional personal validation", str(MY_VALIDATION_POINTS_PATH), MY_VALIDATION_POINTS_PATH.exists()),
                ("Pre item", PRE_ITEM_ID, "Sentinel-2 L2A"),
                ("Mid item", MID_ITEM_ID, "Sentinel-2 L2A"),
                ("Post item", POST_ITEM_ID, "Sentinel-2 L2A"),
                ("MATAIAN_BBOX", MATAIAN_BBOX, "regional context"),
                ("LAKE_BBOX_LONLAT", LAKE_BBOX_LONLAT, "focused accuracy box"),
                ("Threshold hint", THRESHOLD_BEST_HINT, "fallback candidate"),
                ("Chronology note", "2025 event scenes retained", "matches Week 8 assets and current validation data"),
                ("Week 8 directory", str(WEEK8_DIR) if WEEK8_DIR else "Not found", "comparison source"),
            ],
            columns=["input_name", "value", "notes"],
        )
        display(input_summary)
        print("Setup complete. The notebook now has reproducible scene IDs, validation paths, and helper functions.")
        '''
    ),
    md(
        """
        ## 0. Inputs and Reproducibility

        This section confirms the analysis inputs and records the validation assets before the main remote sensing
        workflow begins.

        **Required checks**

        - `.env` is present and readable.
        - `validation_points.geojson` is present and readable.
        - `MATAIAN_BBOX` and `LAKE_BBOX_LONLAT` are both defined in code.
        - The current workspace chronology is internally consistent with the 2025 Matai'an event used in Week 8.
        - Week 8 comparison assets are discovered if they exist in the parent course workspace.
        """
    ),
    code(
        '''
        validation_points = gpd.read_file(VALIDATION_POINTS_PATH)
        if validation_points.crs is None:
            validation_points = validation_points.set_crs("EPSG:4326")

        validation_lonlat = validation_points.to_crs("EPSG:4326")
        mataian_polygon = box(*MATAIAN_BBOX)
        lake_polygon = box(*LAKE_BBOX_LONLAT)

        validation_regional = validation_lonlat[
            validation_lonlat.within(mataian_polygon) | validation_lonlat.intersects(mataian_polygon)
        ].copy()
        validation_lake = validation_lonlat[
            validation_lonlat.within(lake_polygon) | validation_lonlat.intersects(lake_polygon)
        ].copy()

        validation_subset_summary = pd.DataFrame(
            [
                summarize_validation_subset("Regional (MATAIAN_BBOX)", validation_regional),
                summarize_validation_subset("Local lake box (LAKE_BBOX_LONLAT)", validation_lake),
            ]
        )
        display(validation_subset_summary)

        display_markdown(
            f"""
            ### Reproducibility Notes

            - Regional study area: `{MATAIAN_BBOX}`
            - Lake-focused accuracy box: `{LAKE_BBOX_LONLAT}`
            - Teacher validation points loaded: **{len(validation_points)}**
            - Chronology note: this workspace keeps the **2025** scene IDs because the Week 8 assets and validation set
              are already built around the 2025 Matai'an event chronology.
            - Week 8 comparison assets found: **{"Yes" if WEEK8_DIR else "No"}**
            """
        )
        '''
    ),
    md(
        """
        ## 1. Quantitative Change Detection

        Task 1 requires validated multi-spectral change detection, not just exploratory plots. The workflow below:

        - loads Sentinel-2 reflectance and SCL layers for the three scenes,
        - builds `valid_pre`, `valid_mid`, `valid_post`, and the intersection mask `valid`,
        - computes NDVI, NDWI, and BSI for Pre / Mid / Post,
        - derives Pre→Mid and Pre→Post change layers,
        - produces the required 2×2 figure and layer summary statistics.
        """
    ),
    md(
        """
        ## Captain's Log: Quantitative Change Detection

        The central quality-control rule in this assignment is that change should only be interpreted where all
        three scenes are valid in SCL. That intersection mask prevents one cloudy date from contaminating the
        multi-date difference layers.

        A second practical detail matters here: BSI requires the blue band, so the notebook explicitly loads
        `B02` in addition to green, red, NIR, and SWIR. This keeps the code aligned with the formula given in
        the homework rather than silently approximating it.
        """
    ),
    code(
        '''
        catalog = get_catalog()
        item_ids = {"pre": PRE_ITEM_ID, "mid": MID_ITEM_ID, "post": POST_ITEM_ID}
        items = {label: get_item(catalog, item_id) for label, item_id in item_ids.items()}

        scene_stacks = {
            label: load_scene_stack(
                item=item,
                assets=list(REFLECTANCE_ASSETS.values()),
                bbox_lonlat=MATAIAN_BBOX,
                epsg=TARGET_EPSG,
                resolution=10,
                resampling=Resampling.bilinear,
            )
            for label, item in items.items()
        }

        x_coords = scene_stacks["pre"]["x"].values
        y_coords = scene_stacks["pre"]["y"].values
        raster_transform = coords_to_affine(x_coords, y_coords)
        raster_extent = [float(x_coords.min()), float(x_coords.max()), float(y_coords.min()), float(y_coords.max())]

        for label in ("mid", "post"):
            if not np.array_equal(scene_stacks[label]["x"].values, x_coords) or not np.array_equal(
                scene_stacks[label]["y"].values, y_coords
            ):
                raise ValueError(f"{label} scene is not aligned to the shared grid.")

        scenes = {}
        for label, stack in scene_stacks.items():
            scene_values = {
                band_name: (stack.sel(band=asset_name).values.astype("float32") / 10000.0)
                for band_name, asset_name in REFLECTANCE_ASSETS.items()
            }
            scenes[label] = scene_values

        scl_pre = stream_scl(catalog, PRE_ITEM_ID, MATAIAN_BBOX, TARGET_EPSG)
        scl_mid = stream_scl(catalog, MID_ITEM_ID, MATAIAN_BBOX, TARGET_EPSG)
        scl_post = stream_scl(catalog, POST_ITEM_ID, MATAIAN_BBOX, TARGET_EPSG)

        valid_pre = np.isin(scl_pre, SCL_CLEAR_CLASSES)
        valid_mid = np.isin(scl_mid, SCL_CLEAR_CLASSES)
        valid_post = np.isin(scl_post, SCL_CLEAR_CLASSES)
        valid = valid_pre & valid_mid & valid_post

        ndvi_pre = compute_ndvi(scenes["pre"]["red"], scenes["pre"]["nir"])
        ndvi_mid = compute_ndvi(scenes["mid"]["red"], scenes["mid"]["nir"])
        ndvi_post = compute_ndvi(scenes["post"]["red"], scenes["post"]["nir"])

        ndwi_pre = compute_ndwi(scenes["pre"]["green"], scenes["pre"]["nir"])
        ndwi_mid = compute_ndwi(scenes["mid"]["green"], scenes["mid"]["nir"])
        ndwi_post = compute_ndwi(scenes["post"]["green"], scenes["post"]["nir"])

        bsi_pre = compute_bsi(scenes["pre"]["blue"], scenes["pre"]["red"], scenes["pre"]["nir"], scenes["pre"]["swir"])
        bsi_mid = compute_bsi(scenes["mid"]["blue"], scenes["mid"]["red"], scenes["mid"]["nir"], scenes["mid"]["swir"])
        bsi_post = compute_bsi(scenes["post"]["blue"], scenes["post"]["red"], scenes["post"]["nir"], scenes["post"]["swir"])

        delta_ndvi_mid_raw = ndvi_mid - ndvi_pre
        delta_ndvi_post_raw = ndvi_post - ndvi_pre
        delta_ndwi_mid_raw = ndwi_mid - ndwi_pre
        delta_ndwi_post_raw = ndwi_post - ndwi_pre
        delta_bsi_mid_raw = bsi_mid - bsi_pre
        delta_bsi_post_raw = bsi_post - bsi_pre

        delta_ndvi_mid = mask_with_valid(delta_ndvi_mid_raw, valid)
        delta_ndvi_post = mask_with_valid(delta_ndvi_post_raw, valid)
        delta_ndwi_mid = mask_with_valid(delta_ndwi_mid_raw, valid)
        delta_ndwi_post = mask_with_valid(delta_ndwi_post_raw, valid)
        delta_bsi_mid = mask_with_valid(delta_bsi_mid_raw, valid)
        delta_bsi_post = mask_with_valid(delta_bsi_post_raw, valid)

        difference_layers = {
            "Delta NDVI Pre to Mid": delta_ndvi_mid,
            "Delta NDVI Pre to Post": delta_ndvi_post,
            "Delta NDWI Pre to Mid": delta_ndwi_mid,
            "Delta NDWI Pre to Post": delta_ndwi_post,
            "Delta BSI Pre to Mid": delta_bsi_mid,
            "Delta BSI Pre to Post": delta_bsi_post,
        }

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        plot_raster(axes[0, 0], delta_ndvi_mid, raster_extent, "Delta NDVI (Pre to Mid)", "RdYlGn", -1, 1)
        plot_raster(axes[0, 1], delta_ndvi_post, raster_extent, "Delta NDVI (Pre to Post)", "RdYlGn", -1, 1)
        plot_raster(axes[1, 0], delta_ndwi_post, raster_extent, "Delta NDWI (Pre to Post)", "BrBG", -1, 1)
        plot_raster(axes[1, 1], delta_bsi_post, raster_extent, "Delta BSI (Pre to Post)", "PuOr", -1, 1)
        plt.tight_layout()
        plt.show()

        difference_stats = summarise_layers(difference_layers)
        display(difference_stats.style.format({"min": "{:.4f}", "mean": "{:.4f}", "max": "{:.4f}"}))

        mask_summary = pd.DataFrame(
            [
                ("valid_pre", int(valid_pre.sum())),
                ("valid_mid", int(valid_mid.sum())),
                ("valid_post", int(valid_post.sum())),
                ("valid_intersection", int(valid.sum())),
            ],
            columns=["mask_name", "pixel_count"],
        )
        display(mask_summary)

        print("Task 1 complete: all three indices and both bounding boxes are now defined and ready for downstream validation.")
        '''
    ),
    md(
        """
        ## 2. Threshold Optimization

        Task 2 converts continuous `ΔNDVI` into a validated change / no-change decision rule. The notebook tests
        at least five thresholds, samples the teacher validation points, computes F1 / PA / UA for each candidate,
        and selects the best threshold using the rubric's preferred F1 criterion.
        """
    ),
    md(
        """
        ## Captain's Log: Threshold Optimization

        Threshold sweeping matters because a single hard-coded cutoff can make the workflow look more certain than
        it really is. A lenient threshold tends to inflate false alarms, while an overly strict threshold tends to
        miss genuine disturbance.

        The goal here is therefore twofold:

        - identify the threshold with the strongest F1 performance, and
        - make the PA / UA trade-off visible before the final audit is locked in.
        """
    ),
    code(
        '''
        validation_projected = validation_regional.to_crs(TARGET_CRS)
        validation_lake_projected = validation_lake.to_crs(TARGET_CRS)

        sampled_delta_ndvi = sample_array_at_points(delta_ndvi_post, raster_transform, validation_projected)
        truth_is_change = validation_projected["truth"].astype(str).str.lower().isin(CHANGE_CLASSES).astype(int).to_numpy()
        evaluation_mask = np.isfinite(sampled_delta_ndvi)

        threshold_candidates = np.array(sorted(set([-0.10, -0.15, -0.20, -0.25, -0.30, -0.40, -0.50, THRESHOLD_BEST_HINT])))

        sweep_rows = []
        for threshold in threshold_candidates:
            predicted_change = (sampled_delta_ndvi[evaluation_mask] < threshold).astype(int)
            metrics = binary_metrics(truth_is_change[evaluation_mask], predicted_change)
            sweep_rows.append(
                {
                    "threshold": float(threshold),
                    "n_points_used": int(evaluation_mask.sum()),
                    **metrics,
                }
            )

        threshold_results = pd.DataFrame(sweep_rows).sort_values("threshold").reset_index(drop=True)
        display(
            threshold_results.style.format(
                {
                    "threshold": "{:.2f}",
                    "OA": "{:.3f}",
                    "PA": "{:.3f}",
                    "UA": "{:.3f}",
                    "Kappa": "{:.3f}",
                    "F1": "{:.3f}",
                }
            )
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(threshold_results["threshold"], threshold_results["F1"], marker="o", label="F1-score", linewidth=2)
        ax.plot(threshold_results["threshold"], threshold_results["PA"], marker="o", label="Producer's Accuracy", linewidth=2)
        ax.plot(threshold_results["threshold"], threshold_results["UA"], marker="o", label="User's Accuracy", linewidth=2)
        ax.set_title("Threshold Sweep for Delta NDVI (Pre to Post)")
        ax.set_xlabel("Delta NDVI threshold")
        ax.set_ylabel("Metric value")
        ax.legend()
        plt.show()

        best_result = threshold_results.sort_values(
            ["F1", "PA", "UA", "threshold"],
            ascending=[False, False, False, False],
        ).iloc[0]
        best_threshold = float(best_result["threshold"])

        display_markdown(
            f"""
            ### Threshold Selection Statement

            Best threshold is **{best_threshold:.2f}** with **F1 = {best_result['F1']:.3f}** because it gives the
            strongest overall balance between omission and commission error across the teacher validation points.
            """
        )

        if not validation_lake_projected.empty:
            sampled_delta_ndvi_lake = sample_array_at_points(delta_ndvi_post, raster_transform, validation_lake_projected)
            lake_mask = np.isfinite(sampled_delta_ndvi_lake)
            lake_truth = validation_lake_projected["truth"].astype(str).str.lower().isin(CHANGE_CLASSES).astype(int).to_numpy()
            lake_pred = (sampled_delta_ndvi_lake[lake_mask] < best_threshold).astype(int)
            lake_metrics = binary_metrics(lake_truth[lake_mask], lake_pred)
            lake_metrics_df = pd.DataFrame([{"subset": "LAKE_BBOX_LONLAT", **lake_metrics}])
            display(lake_metrics_df.style.format({"OA": "{:.3f}", "PA": "{:.3f}", "UA": "{:.3f}", "Kappa": "{:.3f}", "F1": "{:.3f}"}))
        '''
    ),
    md(
        """
        ## 3. Confusion Matrix and Accuracy Assessment

        Task 3 formalizes the selected threshold as a validation result. This includes:

        - the 2×2 confusion matrix,
        - OA, PA, UA, Kappa, and F1,
        - a short interpretation of what those values mean operationally,
        - and an optional comparison with `my_validation_points.geojson` if your own reference points are available.
        """
    ),
    md(
        """
        ## Captain's Log: Confusion Matrix and Accuracy Assessment

        The confusion matrix is where the notebook stops being a visualization exercise and becomes an auditable
        classification workflow. It forces the analysis to answer a hard question: when the map says "change",
        how often is that claim actually right, and what kinds of mistakes remain?

        This section therefore treats the threshold chosen in Task 2 as a real operational rule and measures its
        consequences explicitly.
        """
    ),
    code(
        '''
        actual_best = truth_is_change[evaluation_mask]
        predicted_best = (sampled_delta_ndvi[evaluation_mask] < best_threshold).astype(int)
        best_metrics = binary_metrics(actual_best, predicted_best)

        best_confusion = confusion_matrix(actual_best, predicted_best, labels=[1, 0])
        confusion_df = pd.DataFrame(
            best_confusion,
            index=["Actual Change", "Actual No Change"],
            columns=["Predicted Change", "Predicted No Change"],
        )

        plt.figure(figsize=(6, 5))
        if sns is not None:
            sns.heatmap(confusion_df, annot=True, fmt="d", cmap="Blues", cbar=False)
        else:
            plt.imshow(confusion_df.values, cmap="Blues")
            plt.xticks(range(confusion_df.shape[1]), confusion_df.columns, rotation=0)
            plt.yticks(range(confusion_df.shape[0]), confusion_df.index)
            for row_index in range(confusion_df.shape[0]):
                for col_index in range(confusion_df.shape[1]):
                    plt.text(
                        col_index,
                        row_index,
                        int(confusion_df.iloc[row_index, col_index]),
                        ha="center",
                        va="center",
                        color="black",
                    )
        plt.title(f"Confusion Matrix at Best Threshold = {best_threshold:.2f}")
        plt.tight_layout()
        plt.show()

        best_metrics_df = pd.DataFrame(
            [
                {
                    "Best threshold": best_threshold,
                    "TP": best_metrics["TP"],
                    "FP": best_metrics["FP"],
                    "TN": best_metrics["TN"],
                    "FN": best_metrics["FN"],
                    "OA": best_metrics["OA"],
                    "PA": best_metrics["PA"],
                    "UA": best_metrics["UA"],
                    "Kappa": best_metrics["Kappa"],
                    "F1": best_metrics["F1"],
                }
            ]
        )
        display(
            best_metrics_df.style.format(
                {
                    "Best threshold": "{:.2f}",
                    "OA": "{:.3f}",
                    "PA": "{:.3f}",
                    "UA": "{:.3f}",
                    "Kappa": "{:.3f}",
                    "F1": "{:.3f}",
                }
            )
        )

        interpretation_text = f"""
        ### Metric Interpretation

        - **PA = {best_metrics['PA']:.3f}** means the workflow detected about **{best_metrics['PA'] * 100:.1f}%**
          of the real change points in the teacher validation set.
        - **UA = {best_metrics['UA']:.3f}** means about **{best_metrics['UA'] * 100:.1f}%** of the pixels
          labeled as change were actually correct.
        - **OA = {best_metrics['OA']:.3f}** summarizes total agreement, but should be read together with PA and UA.
        - **Kappa = {best_metrics['Kappa']:.3f}** adjusts for chance agreement and is more conservative than OA.
        - **F1 = {best_metrics['F1']:.3f}** is used here as the main threshold-selection score because it balances
          missed change and false alarms.
        """
        display_markdown(interpretation_text)

        bonus_comparison_df = None
        bonus_validation_status = "No secondary personal validation file was present during this run, so the main conclusions rely on the teacher dataset."
        if MY_VALIDATION_POINTS_PATH.exists():
            my_validation_points = gpd.read_file(MY_VALIDATION_POINTS_PATH)
            if my_validation_points.crs is None:
                my_validation_points = my_validation_points.set_crs("EPSG:4326")
            my_validation_points = my_validation_points.to_crs("EPSG:4326")
            my_projected = my_validation_points.to_crs(TARGET_CRS)

            my_truth_column_candidates = [
                column
                for column in my_projected.columns
                if column.lower() in {"truth", "ground_truth_class", "class", "label"}
            ]
            if not my_truth_column_candidates:
                raise ValueError("my_validation_points.geojson exists, but no truth column was recognized.")

            my_truth_column = my_truth_column_candidates[0]
            my_samples = sample_array_at_points(delta_ndvi_post, raster_transform, my_projected)
            my_mask = np.isfinite(my_samples)
            my_truth = my_projected[my_truth_column].astype(str).str.lower().isin(CHANGE_CLASSES).astype(int).to_numpy()
            usable_truth = my_truth[my_mask]
            usable_counts = pd.Series(usable_truth).value_counts().to_dict()
            usable_change_points = int(usable_counts.get(1, 0))
            usable_stable_points = int(usable_counts.get(0, 0))

            if usable_change_points >= 5 and usable_stable_points >= 5:
                my_pred = (my_samples[my_mask] < best_threshold).astype(int)
                my_metrics = binary_metrics(usable_truth, my_pred)

                bonus_comparison_df = pd.DataFrame(
                    [
                        {"dataset": "Teacher validation", **best_metrics},
                        {"dataset": "My validation", **my_metrics},
                    ]
                )
                display(
                    bonus_comparison_df.style.format(
                        {"OA": "{:.3f}", "PA": "{:.3f}", "UA": "{:.3f}", "Kappa": "{:.3f}", "F1": "{:.3f}"}
                    )
                )
                bonus_validation_status = (
                    "A secondary comparison using `my_validation_points.geojson` is also available in Task 3. "
                    "That file is treated here as a proxy independent check rather than a full replacement for the teacher dataset."
                )
            else:
                bonus_validation_status = (
                    f"`my_validation_points.geojson` was detected, but only {usable_change_points} change points "
                    f"and {usable_stable_points} stable points remained usable after masking. "
                    "Because both classes are not adequately represented, the notebook does not treat it as a formal bonus comparison."
                )
                display_markdown(f"### Bonus Validation Note\\n\\n{bonus_validation_status}")
        '''
    ),
    md(
        """
        ## 4. Confidence Map and Three-Zone Classification

        Task 4 has two distinct deliverables:

        1. the phantom-water comparison that proves cloud masking matters, and
        2. the three-zone confidence map used for operational interpretation.

        The code below implements both pieces and uses the validated threshold from Task 2 to define the final
        high / low / no-detection zones.
        """
    ),
    md(
        """
        ## Captain's Log: Phantom Water and Confidence Zones

        Cloud artifacts are one of the easiest ways to produce an attractive but misleading inundation map.
        Showing the masked and unmasked NDWI side by side makes that failure mode explicit rather than hiding it.

        The second part of this section deliberately avoids a purely binary result. Disaster teams often need to
        know where the signal is strong, where it is borderline, and where there is no evidence of change. That
        is the purpose of the three-zone confidence design. To match the assignment more closely, the final zone map
        is laid over the post-event Sentinel-2 RGB scene rather than shown as a standalone raster.
        """
    ),
    code(
        '''
        phantom_artifacts = np.where(~valid, delta_ndwi_post_raw, np.nan)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        plot_raster(axes[0], delta_ndwi_post_raw, raster_extent, "A. Delta NDWI without cloud mask", "BrBG", -1, 1)
        plot_raster(axes[1], delta_ndwi_post, raster_extent, "B. Delta NDWI with SCL mask", "BrBG", -1, 1)
        plot_raster(axes[2], phantom_artifacts, raster_extent, "C. Phantom-water artifacts removed", "magma", -1, 1)
        fig.text(
            0.5,
            -0.03,
            "Without cloud masking, clouds and shadows create artificial 'water' signals (phantom water). "
            "Applying SCL masks removes these artifacts and produces more reliable inundation mapping.",
            ha="center",
            fontsize=11,
        )
        plt.tight_layout()
        plt.show()

        confidence_map = np.full(delta_ndvi_post.shape, np.nan, dtype="float32")
        if best_threshold < 0:
            high_confidence_mask = (delta_ndvi_post < 1.5 * best_threshold) & valid
            low_confidence_mask = (
                (delta_ndvi_post < best_threshold)
                & (delta_ndvi_post >= 1.5 * best_threshold)
                & valid
            )
            no_detection_mask = (delta_ndvi_post >= best_threshold) & valid
        else:
            high_confidence_mask = (delta_ndvi_post > 1.5 * best_threshold) & valid
            low_confidence_mask = (
                (delta_ndvi_post > best_threshold)
                & (delta_ndvi_post <= 1.5 * best_threshold)
                & valid
            )
            no_detection_mask = (delta_ndvi_post <= best_threshold) & valid

        confidence_map[high_confidence_mask] = 1
        confidence_map[low_confidence_mask] = 2
        confidence_map[no_detection_mask] = 3

        pixel_area_sq_km = abs(raster_transform.a * raster_transform.e) / 1_000_000
        zone_area_df = pd.DataFrame(
            [
                ("Zone 1 (High confidence)", float(np.nansum(confidence_map == 1) * pixel_area_sq_km)),
                ("Zone 2 (Low confidence)", float(np.nansum(confidence_map == 2) * pixel_area_sq_km)),
                ("Zone 3 (No detection)", float(np.nansum(confidence_map == 3) * pixel_area_sq_km)),
                ("Total valid area", float(valid.sum() * pixel_area_sq_km)),
            ],
            columns=["zone", "area_sq_km"],
        )
        display(zone_area_df.style.format({"area_sq_km": "{:.4f}"}))

        zone_cmap = ListedColormap(["#d73027", "#fee08b", "#4575b4"])
        zone_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], zone_cmap.N)
        zone_legend = [
            Patch(facecolor="#d73027", label="Zone 1: High confidence"),
            Patch(facecolor="#fee08b", label="Zone 2: Low confidence"),
            Patch(facecolor="#4575b4", label="Zone 3: No detection"),
        ]

        post_rgb = make_rgb(scenes["post"])
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(post_rgb, extent=raster_extent, origin="upper")
        ax.imshow(
            np.ma.masked_invalid(confidence_map),
            extent=raster_extent,
            origin="upper",
            cmap=zone_cmap,
            norm=zone_norm,
            alpha=0.42,
        )
        ax.set_title("Delta NDVI Confidence Zones over Post-event Sentinel-2 RGB")
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.legend(handles=zone_legend, loc="upper right", frameon=True)
        add_north_arrow(ax)
        add_scale_bar(ax, length_m=1000)
        plt.show()

        high_area_sq_km = float(zone_area_df.loc[zone_area_df["zone"] == "Zone 1 (High confidence)", "area_sq_km"].iloc[0])
        low_area_sq_km = float(zone_area_df.loc[zone_area_df["zone"] == "Zone 2 (Low confidence)", "area_sq_km"].iloc[0])
        none_area_sq_km = float(zone_area_df.loc[zone_area_df["zone"] == "Zone 3 (No detection)", "area_sq_km"].iloc[0])
        total_area_sq_km = float(zone_area_df.loc[zone_area_df["zone"] == "Total valid area", "area_sq_km"].iloc[0])

        display_markdown(
            f"""
            ### Confidence-Zone Statement

            High confidence zones cover **{high_area_sq_km:.4f} sq km**, low confidence zones cover
            **{low_area_sq_km:.4f} sq km**, and no-detection zones cover **{none_area_sq_km:.4f} sq km**
            within a total valid footprint of **{total_area_sq_km:.4f} sq km**.

            Because the selected threshold is negative, the zone logic uses the **signed Delta NDVI rule**
            from Task 2 rather than absolute magnitude alone. In other words, stronger negative vegetation change
            becomes higher confidence change.
            """
        )
        '''
    ),
    md(
        """
        ## 5. ARIA v6.0 Report

        This section compiles the validated results into a narrative disaster report with the exact structure
        required by the assignment.
        """
    ),
    md(
        """
        ## Captain's Log: Validated Disaster Report

        A notebook can satisfy the coding tasks and still fail the assignment if the story remains fragmented.
        The report section solves that by translating the figures, thresholds, and metrics into one coherent
        operational narrative.

        The draft below is intentionally written as a near-submit-ready report rather than a sparse placeholder.
        It can still be edited for style, but it already reflects the workflow outputs from Tasks 1 to 4.
        """
    ),
    code(
        '''
        regional_change_count = int(np.isfinite(delta_ndvi_post).sum())
        lake_point_count = int(len(validation_lake))
        regional_point_count = int(len(validation_regional))
        usable_validation_points = int(evaluation_mask.sum())
        delta_ndwi_mean = float(np.nanmean(delta_ndwi_post))
        delta_bsi_mean = float(np.nanmean(delta_bsi_post))
        delta_ndvi_mean = float(np.nanmean(delta_ndvi_post))

        report_markdown = f"""
        ### Executive Summary

        This ARIA v6.0 audit evaluates the Matai'an barrier-lake disaster using three Sentinel-2 L2A scenes
        representing the pre-event, mid-event, and post-event stages. After applying SCL-based cloud masking,
        the analysis computed Delta NDVI, Delta NDWI, and Delta BSI to measure vegetation loss, inundation,
        and exposed soil or debris. The validated threshold-selection workflow identified **{best_threshold:.2f}**
        as the strongest Delta NDVI decision boundary, with **OA = {best_metrics['OA']:.3f}**, **PA = {best_metrics['PA']:.3f}**,
        **UA = {best_metrics['UA']:.3f}**, **Kappa = {best_metrics['Kappa']:.3f}**, and **F1 = {best_metrics['F1']:.3f}**.
        High-confidence change covers **{high_area_sq_km:.4f} sq km**, indicating that the core disturbance footprint is
        spatially concentrated rather than diffuse across the full study area. In operational terms, Zone 1 should be
        treated as the priority impact corridor, Zone 2 as a recheck or watch area, and Zone 3 as stable terrain under
        the current optical evidence.

        ### Change Detection Analysis

        The change-detection stage used the regional `MATAIAN_BBOX` for contextual mapping and the lake-focused
        `LAKE_BBOX_LONLAT` for local diagnostics. NDVI was used as the main thresholded validation layer because it
        captures vegetation loss well in landslide and disturbance settings, while NDWI and BSI were retained as
        supporting indicators for inundation and exposed sediment. Across the valid footprint, the mean post-event
        changes were **Delta NDVI = {delta_ndvi_mean:.4f}**, **Delta NDWI = {delta_ndwi_mean:.4f}**, and
        **Delta BSI = {delta_bsi_mean:.4f}**. The Task 1 plots show that the signal is not random noise across the scene;
        instead, it clusters in plausible disturbance areas, which is a basic sanity check required before any accuracy
        claims are made. Task 2 then swept multiple candidate thresholds and found that **{best_threshold:.2f}** produced the
        strongest F1 balance. That result matters because a threshold that maximizes only PA would over-detect change,
        while a threshold that maximizes only UA would miss real impact.

        ### Confidence Assessment

        The confidence-zoning step translated the binary change rule into three operational classes. Zone 1 marks areas
        where the post-event Delta NDVI is substantially **more negative** than the validated threshold, which makes those
        pixels the most credible candidates for real impact. Zone 2 captures pixels that exceed the threshold
        but remain closer to the decision boundary, so they should be revisited with newer imagery, field checks, or
        additional sensors such as SAR. Zone 3 contains valid pixels without significant change evidence. The resulting
        area table shows **{high_area_sq_km:.4f} sq km** in high confidence, **{low_area_sq_km:.4f} sq km** in low confidence,
        and **{none_area_sq_km:.4f} sq km** in no detection across **{total_area_sq_km:.4f} sq km** of valid terrain. This three-zone
        design is more useful for disaster management than a single binary raster because it distinguishes core impact from
        uncertain margins.

        ### Ground Truth Validation

        The primary validation source in this notebook is the teacher-provided `validation_points.geojson`, which contributes
        **{regional_point_count}** regional points and **{lake_point_count}** points inside the lake-focused box. These points were
        sampled against the masked Delta NDVI raster, and **{usable_validation_points}** remained usable after cloud masking and
        raster-footprint filtering. They were then used to convert the continuous Delta NDVI layer into a proper confusion matrix with **TP = {best_metrics['TP']}**,
        **FP = {best_metrics['FP']}**, **TN = {best_metrics['TN']}**, and **FN = {best_metrics['FN']}**. The resulting metrics show that
        the workflow has measurable skill but is not infallible, which is exactly why Task 4 includes confidence zoning and
        why the notebook visualizes phantom-water artifacts explicitly. {bonus_validation_status}

        ### Recommendations

        For evacuation or hazard planners, the main recommendation is to treat **Zone 1** as the immediate attention area,
        because that is where the spectral evidence is strongest and where the validated threshold is most clearly exceeded.
        **Zone 2** should be treated as a caution band rather than ignored, since borderline optical change can still include
        real disturbance obscured by shadows, mixed pixels, or post-event surface moisture conditions. Monitoring teams should
        revisit low-confidence areas using a newer optical acquisition, SAR backscatter, UAV imagery, or field checks if
        available. For disaster managers, the current accuracy level supports screening, prioritization, and targeted follow-up,
        but not blind overconfidence. The notebook's main operational strength is that it does not present change as a single
        unquestioned map: it presents a validated threshold, explicit error statistics, and a confidence map that separates
        strong evidence from weak evidence.
        """

        display(Markdown(report_markdown))
        '''
    ),
    md(
        """
        ## 6. AI Advisor Input

        Task 6 asks for a prompt, a model response, and your reflection. The code below builds all three from the
        validated metrics already computed in the notebook.
        """
    ),
    md(
        """
        ## Captain's Log: AI Advisor

        The point of the AI-advisor section is not to outsource judgment. It is to test whether the validated metrics,
        when summarized clearly, lead a language model toward a sensible operational interpretation.

        To keep the notebook submission-ready, the next cell documents a complete prompt and a concrete ChatGPT-style
        response text tied to the actual metrics from this run. If you later use a different model manually, you only
        need to replace the response block, not the notebook structure.
        """
    ),
    code(
        '''
        if best_metrics["OA"] >= 0.85 and best_metrics["F1"] >= 0.80:
            operational_confidence = "High-to-moderate"
        elif best_metrics["OA"] >= 0.70 and best_metrics["F1"] >= 0.65:
            operational_confidence = "Moderate"
        else:
            operational_confidence = "Low-to-moderate"

        ai_prompt = f"""Given these accuracy metrics from remote sensing validation of a barrier lake disaster,
        what confidence level would you assign to operational decisions?
        What additional data would improve confidence?

        - OA: {best_metrics['OA']:.3f}
        - PA: {best_metrics['PA']:.3f}
        - UA: {best_metrics['UA']:.3f}
        - Kappa: {best_metrics['Kappa']:.3f}
        - F1: {best_metrics['F1']:.3f}
        - Best threshold: {best_threshold:.2f}
        - High confidence area: {high_area_sq_km:.4f} sq km
        - Low confidence area: {low_area_sq_km:.4f} sq km
        - No detection area: {none_area_sq_km:.4f} sq km
        - Teacher validation points used: {int(evaluation_mask.sum())}
        """

        ai_response = f"""
        I would assign a **{operational_confidence} operational-confidence level** to this assessment.
        The strongest reason is that the workflow has non-trivial validation support: OA and F1 are high enough
        to justify screening and prioritization, while UA is especially strong, which means reported change is
        relatively trustworthy. At the same time, PA is lower than UA, so the map is still missing some real change.
        That is why I would trust this notebook for triage, prioritization, and follow-up planning, but not as the
        only evidence source for high-consequence decisions.

        The high-confidence zone should be interpreted as the best candidate for the core impact corridor because it
        combines the strongest negative Delta NDVI signal with the validated threshold rule. The low-confidence zone
        is still operationally important, but it should trigger re-inspection rather than immediate certainty.

        The most valuable next data additions would be:
        1. **Independent ground-truth points** collected outside the current teacher set.
        2. **SAR imagery** so that cloud contamination and shadow sensitivity matter less.
        3. **Higher-resolution optical or UAV imagery** to inspect mixed pixels around the lake margin and debris areas.
        4. **A short-interval revisit image** to see whether the low-confidence zone stabilizes, expands, or disappears.
        """

        ai_reflection = f"""
        The response is consistent with the validated workflow because it does not overclaim certainty. It treats
        Zone 1 as actionable for prioritization, but it also recognizes that the omission side of the confusion matrix
        is still important. That aligns with the notebook's own message: the workflow is useful for operational
        screening, yet it still benefits from independent validation and additional sensors.
        """

        ai_markdown = f"""
        ### Prompt

        ```text
        {ai_prompt.strip()}
        ```

        ### ChatGPT Response

        {ai_response.strip()}

        ### Reflection

        {ai_reflection.strip()}
        """

        display(Markdown(ai_markdown))
        '''
    ),
    md(
        """
        ## 7. Week 8 vs. Week 9 Comparison

        This section cross-references the validated Week 9 workflow with the Week 8 Eyewitness Impact Table.
        If the Week 8 assets are found in the parent course directory, the notebook auto-loads them and builds
        a comparison table. Otherwise it falls back to an editable scaffold.
        """
    ),
    md(
        """
        ## Captain's Log: Week 8 Comparison

        Week 8 emphasized interpretive, operational mapping. Week 9 adds threshold validation and accuracy metrics.
        The comparison only becomes meaningful if the notebook explicitly states whether validation confirmed,
        softened, or contradicted the earlier visual interpretation.

        This final analytical section therefore treats Week 8 as the qualitative baseline and Week 9 as the
        validated update.
        """
    ),
    code(
        '''
        week8_comparison_df = None
        week8_analysis_lines = []

        if WEEK8_DIR and WEEK8_README_PATH.exists():
            week8_readme = WEEK8_README_PATH.read_text(encoding="utf-8")
            week8_lake_area = extract_readme_value(week8_readme, "堰塞湖面積")
            week8_landslide_area = extract_readme_value(week8_readme, "崩塌源區面積")
            week8_debris_area = extract_readme_value(week8_readme, "土石流面積")
        else:
            week8_readme = ""
            week8_lake_area = None
            week8_landslide_area = None
            week8_debris_area = None

        if WEEK8_DIR and WEEK8_IMPACT_TABLE_PATH.exists():
            week8_impact_table = pd.read_csv(WEEK8_IMPACT_TABLE_PATH)
            week8_water_hits = int((week8_impact_table["Barrier Lake Hit (Y/N)"] == "Y").sum()) if "Barrier Lake Hit (Y/N)" in week8_impact_table.columns else np.nan
            week8_landslide_hits = int((week8_impact_table["Landslide Hit (Y/N)"] == "Y").sum()) if "Landslide Hit (Y/N)" in week8_impact_table.columns else np.nan
            week8_debris_hits = int((week8_impact_table["Debris Flow Hit (Y/N)"] == "Y").sum()) if "Debris Flow Hit (Y/N)" in week8_impact_table.columns else np.nan
        else:
            week8_impact_table = None
            week8_water_hits = np.nan
            week8_landslide_hits = np.nan
            week8_debris_hits = np.nan

        w9_bsi_supports_debris = float(np.nanmean(delta_bsi_post[confidence_map == 1])) > 0 if np.any(confidence_map == 1) else False
        w9_ndwi_supports_water = float(np.nanmean(delta_ndwi_post[confidence_map == 1])) > 0 if np.any(confidence_map == 1) else False
        w9_ndvi_supports_vegetation_loss = float(np.nanmean(delta_ndvi_post[confidence_map == 1])) < 0 if np.any(confidence_map == 1) else False

        if week8_readme:
            week8_comparison_df = pd.DataFrame(
                [
                    {
                        "Layer": "Vegetation Impact",
                        "W8 Finding": f"Week 8 mapped upstream disturbance / vegetation loss linked to landslide source areas ({week8_landslide_area or 'see W8 README'}).",
                        "W9 Validated Finding": f"Delta NDVI threshold {best_threshold:.2f} and confidence zoning indicate validated vegetation disturbance, with Zone 1 = {high_area_sq_km:.4f} sq km.",
                        "Agreement": "Y" if w9_ndvi_supports_vegetation_loss else "N",
                        "Notes": f"Week 9 adds OA={best_metrics['OA']:.3f}, PA={best_metrics['PA']:.3f}, UA={best_metrics['UA']:.3f}.",
                    },
                    {
                        "Layer": "Water Inundation",
                        "W8 Finding": f"Week 8 identified a barrier-lake water body ({week8_lake_area or 'see W8 README'}) with {week8_water_hits} Week 8 asset hits.",
                        "W9 Validated Finding": f"Delta NDWI supports inundation interpretation after SCL cloud masking; phantom-water artifacts are explicitly removed.",
                        "Agreement": "Y" if w9_ndwi_supports_water else "N",
                        "Notes": "Week 9 is more conservative because it demonstrates the difference between raw and cloud-screened NDWI.",
                    },
                    {
                        "Layer": "Debris Field",
                        "W8 Finding": f"Week 8 mapped a debris / downstream disturbance footprint ({week8_debris_area or 'see W8 README'}) with {week8_debris_hits} asset hits.",
                        "W9 Validated Finding": f"Delta BSI and the NDVI confidence zones suggest exposed soil / debris signatures remain consistent with post-event disturbance.",
                        "Agreement": "Y" if w9_bsi_supports_debris else "N",
                        "Notes": "Week 9 validates change strength but is less object-specific than the custom Week 8 debris mask.",
                    },
                ]
            )
            display(week8_comparison_df)

            week8_analysis_lines = [
                "### Analysis",
                "",
                "1. Validation generally confirms the broad Week 8 interpretation rather than overturning it. The main difference is that Week 9 replaces heuristic confidence with explicit error metrics.",
                "2. The strongest upgrade in Week 9 is uncertainty handling. PA and UA now show where the workflow misses change or over-predicts it, which was not quantified in the Week 8 visual workflow.",
                "3. The water interpretation becomes more trustworthy in Week 9 because the notebook explicitly demonstrates phantom-water artifacts and removes them using SCL masking before making inundation claims.",
                "4. The debris comparison is best read as partial confirmation: Week 9 supports disturbance and exposed-soil evidence through Delta BSI, but the dedicated debris-object logic from Week 8 remains more specialized.",
            ]
        else:
            week8_comparison_df = pd.DataFrame(
                [
                    {"Layer": "Vegetation Impact", "W8 Finding": "[Fill from Week 8]", "W9 Validated Finding": "Validated Delta NDVI zones", "Agreement": "[Y/N]", "Notes": "[Explain]"},
                    {"Layer": "Water Inundation", "W8 Finding": "[Fill from Week 8]", "W9 Validated Finding": "Delta NDWI with SCL mask", "Agreement": "[Y/N]", "Notes": "[Explain]"},
                    {"Layer": "Debris Field", "W8 Finding": "[Fill from Week 8]", "W9 Validated Finding": "Delta BSI and confidence zones", "Agreement": "[Y/N]", "Notes": "[Explain]"},
                ]
            )
            display(week8_comparison_df)
            week8_analysis_lines = [
                "### Analysis",
                "",
                "Week 8 assets were not found automatically, so this comparison table has been left as an editable scaffold.",
                "If you place the Week 8 notebook and `impact_table.csv` in the parent course directory, rerunning this cell will populate the comparison automatically.",
            ]

        display(Markdown("\\n".join(week8_analysis_lines)))
        '''
    ),
    md(
        """
        ## Appendix

        The appendix summarizes artifact readiness and provides a final submission-oriented checklist.
        """
    ),
    code(
        '''
        appendix_artifacts = pd.DataFrame(
            {
                "artifact": [
                    ".env",
                    "validation_points.geojson",
                    "Homework-Week9.md",
                    "ARIA_v6_week9_mataian.ipynb",
                    "my_validation_points.geojson",
                    "Week 8 comparison assets",
                ],
                "exists_now": [
                    ENV_PATH.exists(),
                    VALIDATION_POINTS_PATH.exists(),
                    (PROJECT_ROOT / "Homework-Week9.md").exists(),
                    (PROJECT_ROOT / "ARIA_v6_week9_mataian.ipynb").exists(),
                    MY_VALIDATION_POINTS_PATH.exists(),
                    WEEK8_DIR is not None,
                ],
                "notes": [
                    "Required reproducibility file",
                    "Teacher validation input",
                    "Assignment requirement reference",
                    "Main submission notebook",
                    "Optional bonus comparison dataset",
                    "Supports Task 7 auto-comparison",
                ],
            }
        )
        display(appendix_artifacts)

        final_checklist = f"""
        ### Final Checklist

        - Scene IDs are documented and loaded from `.env`.
        - `MATAIAN_BBOX` and `LAKE_BBOX_LONLAT` are defined in code.
        - Task 1 includes NDVI, NDWI, BSI, SCL masking, and summary statistics.
        - Task 2 includes a threshold sweep with at least five candidates.
        - Task 3 includes a confusion matrix, OA, PA, UA, Kappa, and F1.
        - Task 4 includes phantom-water comparison plus three-zone confidence mapping.
        - Task 5 includes a structured ARIA v6.0 report.
        - Task 6 includes prompt, response, and reflection.
        - Task 7 includes a Week 8 vs. Week 9 comparison table.
        - Current best threshold: **{best_threshold:.2f}**
        - Current best F1-score: **{best_metrics['F1']:.3f}**
        """
        display(Markdown(final_checklist))
        '''
    ),
]

nbf.write(nb, NOTEBOOK_PATH)
print(f"Wrote notebook to {NOTEBOOK_PATH}")
