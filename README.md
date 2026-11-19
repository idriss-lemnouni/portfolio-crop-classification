# Multi-Temporal Crop Classification Using Machine Learning

Classify crops inside known parcel footprints from Sentinel-2 observations. The benchmark asks whether seasonal features improve transfer to geographically held-out patches. Model outputs describe already delineated fragments.

![Held-out parcel macro-F1](reports/figures/spatial-model-comparison.png)

## Data and design

The [PASTIS dataset](https://zenodo.org/records/5012942) by Vivien Sainte Fare Garnot and Loic Landrieu contains French parcels annotated from the IGN land parcel identification system. The imagery is value-added CNES/Theia data based on Copernicus Sentinel-2. The [source manifest](data/source-manifest.json) pins 25 non-overlapping patches and the IGN mirror commit. Optical and semantic members are checked against the original archive CRCs. Instance annotations are read separately and verified against the pinned mirror hashes. The project publishes aggregate results and a small derived evaluation map.

The original PASTIS record lists Creative Commons Attribution 4.0. The analysis credits the dataset authors, IGN, CNES/Theia and Copernicus Sentinel-2. The archived release contains no original rasters, labels or parcel vectors. [PASTIS catalog and license](https://datasetcatalog.nlm.nih.gov/dataset?q=0002326092)

Within each labeled instance, observations are reduced to median red, near-infrared and shortwave-infrared reflectance, NDVI and NDMI. The single-date forest uses the closest spring observation to June 1. The multi-season models use medians for January–March, April–June and July–September. Class codes follow the [authors’ nomenclature](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Garnot_Panoptic_Segmentation_of_ICCV_2021_supplemental.pdf). Void and background are excluded. Mixed label fragments and fragments with fewer than four crop pixels are ineligible. The classes require at least five training examples.

Official spatial group IDs define train folds 1–2, validation fold 3 and held-out folds 4–5. This benchmark is a fixed subset split, distinct from the paper’s complete cross-validation. Fitted models never see test fragments during training or selection.

## Test results

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| Training majority | 0.000 | 0.012 | 7.4% |
| Single-date random forest | 0.193 | 0.108 | 18.3% |
| Multi-season random forest | 0.301 | 0.306 | 58.4% |
| LightGBM | 0.280 | 0.277 | 54.6% |

The forest selected on validation performs better with seasonal features on 377 scored test fragments. Seventeen test fragments have classes outside the supported training taxonomy. The classification errors propagate to area summaries. For example, reference winter rapeseed totals about 36.8 nominal hectares and the model assigns about 106.8. This calculation counts 10 m pixels within the sampled fragments.

- [Relative class errors](reports/figures/parcel-confusion.png) show where categories overlap.
- [Seasonal signatures](reports/figures/temporal-signatures.png) compare median NDVI for the five most common test classes.
- [TreeSHAP](reports/figures/forest-shap.png) ranks features using 160 test fragments for descriptive interpretation.
- [Nominal hectare comparison](reports/figures/class-area.png) shows class-level differences in area.
- [Held-out patch map](reports/figures/spatial-error-map.png) localizes errors within eligible footprints.

## Reproduce

~~~powershell
python -m pip install -r requirements.txt
python study.py
python -m pytest -q
~~~

To reuse previously acquired PASTIS S2 and TARGET arrays, pass their directory with the input option. The script fetches missing assets into its own cache and retains instance files separately. [Full metrics](reports/metrics.json) include the model comparison, class-level errors, area and feature importance. Generalization to other countries, calendars and unknown footprints remains untested. [Executed notebook](notebooks/analysis.ipynb)

<!-- RELEASE-GALLERY -->

## Architecture and technologies

Pinned patch assets feed parcel-feature extraction, spatial partitioning, scikit-learn and LightGBM, followed by SHAP and spatial error analysis.

## Visualizations

![Class area](reports/figures/class-area.png)

![Forest shap](reports/figures/forest-shap.png)

![Parcel confusion](reports/figures/parcel-confusion.png)

![Spatial error map](reports/figures/spatial-error-map.png)

![Spatial model comparison](reports/figures/spatial-model-comparison.png)

![Temporal signatures](reports/figures/temporal-signatures.png)

[Executed notebook](notebooks/analysis.ipynb) · [Evaluation metrics](reports/metrics.json) · [Local QA](reports/QA.md)

## Future improvements

Test province-level transfer and evaluate crop-area error under an independently delineated parcel inventory.
