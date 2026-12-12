# MangoScope

**Explainable near-infrared prediction of mango dry matter for packhouse review**

[Try the free Hugging Face demo](https://huggingface.co/spaces/csepartha/MangoScope) · [Open the notebook in Google Colab](https://colab.research.google.com/github/ParthaPRay/MangoScope/blob/main/Mango_DMC_V6_Explainable_ML_DL_Colab.ipynb) · [MIT License](LICENSE)

MangoScope estimates dry matter content (DMC) in intact mangoes from near-infrared (NIR) absorbance spectra. It reports DMC as a **percentage of fresh weight** and explains which wavelength bands affect the estimate. A packhouse review workflow uses an empirical prediction interval and a PCA-based spectral check to flag scans for verification.

Developed by **Partha Pratim Ray, Sikkim University, India**.

## Try the demo

1. Open the [public MangoScope Space](https://huggingface.co/spaces/csepartha/MangoScope) and click **Predict dry matter** to score the 24 included scans. The default scan, `v6-v3-11909`, gives an estimate of approximately **15.94% fresh weight**.
2. Click the spectrum or enter wavelengths such as `750, 930–990` to explore the prediction. The fitted model uses all 118 measured wavelengths. Your selection controls highlighting and the masking sensitivity analysis.
3. Upload your own CSV using the [example CSV](demo_mango_scans.csv) as a template. Use one row per scan and include all 118 raw absorbance columns named `699`, `702`, …, `1050` (3 nm spacing). `scan_id` and `lot_id` are optional.
4. Download the batch predictions as CSV or export a report ZIP with tables, vector SVG plots, and 600 dpi PNG figures. Prediction runs in your browser.

The starting **16% cutoff** illustrates the workflow. Check performance on your instruments, mango populations, and harvest seasons before using the review decisions operationally.

## Repository files

| File | Purpose |
| --- | --- |
| [`demo_mango_scans.csv`](demo_mango_scans.csv) | 24 held-out mango scans and the required CSV column layout. |
| [`Mango_DMC_V6_Explainable_ML_DL_Colab.ipynb`](Mango_DMC_V6_Explainable_ML_DL_Colab.ipynb) | Benchmarking, model training, explainability, packhouse review, and export of results. |
| [`packhouse_model.joblib`](packhouse_model.joblib) | Fitted RBF support-vector regressor (RBF-SVR), input scaler, PCA screen, and empirical interval settings for local Python use. |
| [`LICENSE`](LICENSE) | MIT license for the project code and documentation. |

## Reproduce the study in Colab

1. Open the [Colab notebook](https://colab.research.google.com/github/ParthaPRay/MangoScope/blob/main/Mango_DMC_V6_Explainable_ML_DL_Colab.ipynb) and download the [official Version 6 dataset ZIP](https://data.mendeley.com/public-api/zip/46htwnp833/download/6) in your browser.
2. Run Cell 1. In Cell 2, select the ZIP when Colab opens its upload dialog. The cell verifies the CSVs by SHA-256. Run the remaining analysis cells in order. A GPU can speed up CNN training.
3. Run Cells 22–26 before launching the notebook’s MangoScope app cell. That cell can use the model fitted in the current session. Its standalone fallback checks for the original packhouse archive’s model checksum, which differs from the GitHub model file’s checksum.
4. To score a new scan CSV in Colab, set `UPLOAD_NEW_SCANS = True` in Cell 27. Cell 28 bundles the results, fitted models, and publication figures as a ZIP.

The notebook compares partial least squares regression, RBF-SVR, histogram gradient boosting, and a multiscale 1D CNN. It keeps the published Season 4 and Season 5 tests separate and examines the extended holdout as a transfer test without recalibration. Grouped Shapley values summarize contributions from six wavelength bands, and integrated gradients provide a CNN-specific explanation.

## Predict locally in Python

The published model records scikit-learn 1.6.1. Use a matching environment and load the trusted project artifact. Run this example from the repository root for point predictions on the demo scans. Use the hosted app or notebook for intervals, spectral flags, and review decisions.

```bash
python -m pip install numpy==2.4.6 scipy==1.16.3 scikit-learn==1.6.1 pandas==2.2.3 joblib
```

```python
import joblib
import pandas as pd
from scipy.signal import savgol_filter

bundle = joblib.load("packhouse_model.joblib")
scans = pd.read_csv("demo_mango_scans.csv")
wavelengths = [str(nm) for nm in range(699, 1051, 3)]
absorbance = scans[wavelengths].to_numpy(dtype=float)
derivative = savgol_filter(absorbance, 11, 2, deriv=2, delta=3, axis=1)
features = bundle["scaler"].transform(derivative)
scans["predicted_dmc_pct_fw"] = bundle["model"].predict(features)
print(scans[["scan_id", "predicted_dmc_pct_fw"]].round(3).to_string(index=False))
```

## Data citation and license

Anderson, N., Walsh, K., Subedi, P., & Walsh, J. (2026). *Mango DMC and NIR spectra* (Version 6) [Data set]. Mendeley Data. [https://doi.org/10.17632/46htwnp833.6](https://doi.org/10.17632/46htwnp833.6)

The project code and documentation are released under the [MIT License](LICENSE). The source dataset and the included example spectra are attributed to the dataset authors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
