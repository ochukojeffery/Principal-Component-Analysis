# Breast Cancer Referrals: PySpark Preprocessing, PCA and Logistic Regression

**Author:** Ochuko Jeffery Obavbonovbe
**Notebook:** `breast_cancer_referrals.ipynb`
**Dataset:** `BAN6420_M5_breast_cancer_referrals.csv`

## What this notebook does

The notebook uses Apache Spark (PySpark) to prepare breast cancer referral data and build a simple classifier that predicts whether a tumour is benign or malignant.

1. **Load the data** with an explicit schema (`patient_id` and `diagnosis` as strings, 30 numeric measurements as doubles), without `inferSchema`.
2. **Clean the data**: remove duplicate rows, report missing values per column, and fill gaps with median imputation.
3. **Prepare features**: encode the label (`B` = 0.0 benign, `M` = 1.0 malignant), assemble the 30 measurements into one vector, and standardize them to zero mean and unit variance.
4. **PCA**: reduce the 30 features to 2 principal components, print the variance each explains, and plot PC1 vs PC2 coloured by diagnosis.
5. **Logistic regression**: split the data 80/20 (seed 42), fit the preprocessing, PCA and model on the training set only, and evaluate on the test set (accuracy, precision, recall, F1, AUC-ROC, confusion matrix).
6. **Comparison**: fit a second logistic regression on all 30 standardized features and compare it with the 2-component PCA model.

### Features in the data

| Group | Columns |
|---|---|
| Mean values (10) | `mean_radius`, `mean_texture`, `mean_perimeter`, `mean_area`, `mean_smoothness`, `mean_compactness`, `mean_concavity`, `mean_concave_points`, `mean_symmetry`, `mean_fractal_dimension` |
| Standard errors (10) | `radius_error`, `texture_error`, `perimeter_error`, `area_error`, `smoothness_error`, `compactness_error`, `concavity_error`, `concave_points_error`, `symmetry_error`, `fractal_dimension_error` |
| Worst values (10) | `worst_radius`, `worst_texture`, `worst_perimeter`, `worst_area`, `worst_smoothness`, `worst_compactness`, `worst_concavity`, `worst_concave_points`, `worst_symmetry`, `worst_fractal_dimension` |
| Identifier / target | `patient_id`, `diagnosis` (`B` or `M`) |

## Requirements

- **Python** 3.9 to 3.11 (recommended)
- **Java JDK 17** (Spark needs a Java runtime; Eclipse Temurin/Adoptium 17 works well)
- **Python packages:** `pyspark`, `pandas`, `matplotlib`, `jupyter` (or JupyterLab / VS Code with the Jupyter extension)

## Setup

1. **Install Java 17** and confirm it works:
   ```bash
   java -version
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install the Python packages:**
   ```bash
   pip install pyspark pandas matplotlib jupyter
   ```

4. **Put the files together** in one folder:
   ```
   your-project-folder/
   ├── breast_cancer_referrals.ipynb
   └── BAN6420_M5_breast_cancer_referrals.csv
   ```
   The notebook reads the CSV by its file name only, so it must sit in the same folder as the notebook. If you keep it elsewhere, change the `file_path` variable in the data-loading cell.

5. **Update the Java path in the first cell.** The notebook sets `JAVA_HOME` to a Windows path:
   ```python
   os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.x-hotspot"
   ```
   Replace `jdk-17.0.x-hotspot` with the exact folder name of your installed JDK (check `C:\Program Files\Eclipse Adoptium\`). On macOS or Linux, point it at your JDK directory instead, or delete the cell if `JAVA_HOME` is already set on your machine.

## Running the notebook

1. Open a terminal in the project folder and start Jupyter:
   ```bash
   jupyter notebook breast_cancer_referrals.ipynb
   ```
2. Choose **Kernel > Restart & Run All**, or run the cells one at a time from top to bottom.
3. Spark starts in local mode (`local[*]`), so no cluster is needed. The first run may take a little longer while Spark starts up.

### Expected output, in order

| Step | What you should see |
|---|---|
| Load data | Schema, row and column counts, first 5 rows |
| Cleaning | Rows before and after de-duplication, columns with nulls (if any), confirmation that no nulls remain |
| Scaling check | Scaled feature means close to 0 and standard deviations close to 1; class balance of B and M |
| PCA | First 5 rows of PC scores, variance explained by PC1 and PC2, and a scatter plot |
| Model | Train/test row counts, predictions, accuracy / precision / recall / F1 / AUC, confusion matrix |
| Comparison | Accuracy and AUC for all 30 features vs the 2-component PCA model |

## Known issues to fix before "Run All" works

The notebook was reviewed by reading its code, not by running it. A few things need attention:

1. **Missing imports.** The PCA and modelling cells use names that are never imported. Add this to the import cell (or a new cell above the PCA cell):
   ```python
   import matplotlib.pyplot as plt
   from pyspark.ml.feature import PCA
   from pyspark.ml.classification import LogisticRegression
   from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
   ```

2. **`label_indexer` is not defined.** The train/test cell and the comparison cell use `label_indexer`, but the earlier cells name it `indexer`. Add this before the split cell:
   ```python
   label_indexer = StringIndexer(inputCol="diagnosis", outputCol="label", stringOrderType="alphabetAsc")
   ```

3. **Repeated cells.** The data loading and preprocessing steps appear twice (a step-by-step version, then a consolidated version), and the final comparison cell is duplicated. The later cells overwrite `df`, `imputer`, `assembler`, `scaler` and `prepared`, so keep the order as is, or delete the earlier copy once you are happy with the consolidated one.

4. **Column count comment.** One comment says "all 29 measurements", but the schema has **30** numeric features.

## Troubleshooting

| Problem | Likely fix |
|---|---|
| `JAVA_HOME is not set` or `Java gateway process exited` | Check the JDK folder name in the first cell, and make sure `java -version` works in the same terminal |
| `AnalysisException: Path does not exist` | The CSV is not in the notebook's folder, or `file_path` has the wrong name |
| `NameError: name 'PCA' / 'plt' / 'label_indexer' is not defined` | Apply fixes 1 and 2 above |
| `Python worker failed to connect` or version mismatch | Make sure the kernel runs the same Python as `PYSPARK_PYTHON` (the first cell sets this to the current interpreter) |
| Spark very slow or out of memory | Close other apps, or restart the kernel so only one Spark session is open |

## Notes

- The random split uses `seed=42`, so results are reproducible between runs.
- Preprocessing (imputation, scaling, PCA) is fitted on the training set only to avoid data leakage into the test set.
- Weighted precision, recall and F1 are reported, so they are averaged across both classes.
