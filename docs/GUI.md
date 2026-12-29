# FibreMorphNet desktop user guide

This guide describes the PyQt6 desktop application for automated measurement of fibre diameter and axial in-plane orientation in SEM images. It covers the workflow from loading micrographs to exporting the reviewed, pooled results. The example screenshots show the included demonstration image; the displayed values are illustrative and are not reference measurements for your own material.

## 1. Start the application

Follow the [installation instructions](installation.md) and launch FibreMorphNet using `python -m fibremorphnet` in the same Python environment in which it was installed. The application opens without running inference.

For a first test, click **Example**, then **Run analysis**. The bundled example lets you check that image loading, inference, visualisation and export are working before analysing your own images.

## 2. Prepare and load SEM images

- Use SEM images in which the opposing fibre edges are resolved by topographic contrast. FibreMorphNet estimates local diameters, orientations, measurability and centrelines; it does not reconstruct the hidden three-dimensional fibre network.
- Crop out scale bars, labels, information panels, borders and other annotations before analysis. Retain the original pixel calibration. Avoid rescaling the image unless the calibration is updated accordingly.
- Put the images to be analysed in a single folder. Supported extensions are `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff` and `.bmp`. Use unique base filenames, even if the extensions differ. Images are read from the selected folder, not its subfolders.
- Select representative fields of view from the same material and acquisition scale. All images included in a pooled analysis must have a common pixel size. Analyse images acquired at different pixel sizes separately.
- Choose **Browse**, type the folder path, or drag a folder onto the application. The original image can be inspected before inference.

The model was developed for fibre diameters of approximately 2–250 px. A diameter greater than 250 px is outside the calibrated range and is excluded from the histogram calculation. When selecting an acquisition magnification, balance adequate resolution of the thinnest fibres against the risk of excluding the thickest fibres.

## 3. Run inference

The default settings are recommended for reproducing the operating point used in the research article. Advanced options are available through **Settings**.

| Setting | Default | Description |
| --- | --- | --- |
| Weights | `FibreMorphNet_v1.pt` | Bundled trained model checkpoint. |
| Measurability threshold | 0.999 | Retains image-supported measurable fibre locations. |
| Centreline threshold | 0.90 | Centreline confidence threshold for selecting measurement locations. |
| Device | Auto | Uses CUDA when it is available and at least 3 GiB of GPU memory is available. Otherwise, it uses the CPU. CPU and CUDA can also be selected explicitly. |
| Maximum images | Blank | Analyse all images; enter a positive integer to limit the batch. |

The **Computing device** line in the main window identifies the device selected for the next analysis and reports the PyTorch version, CUDA runtime and automatic precision. A CUDA-unavailable warning points to the [CUDA installation guide](CUDA.md). The application never changes the installed PyTorch build automatically.

Inference precision is selected automatically: CPU inference uses FP32 with AMP disabled; CUDA inference uses BF16 automatic mixed precision (AMP) when supported, otherwise FP32 with AMP disabled. Prediction heads use FP32 tensors. No manual precision setting is required.

When CUDA runs out of memory, the application retries the affected image on the CPU and processes the rest of the batch on the CPU. Results already computed on the GPU remain in the batch. The status shows the switch to CPU, and `prediction_manifest.csv` records the device and precision for each processed image.

Click **Run analysis**. Progress and messages appear at the bottom of the window. **Stop** finishes the current image before stopping the batch and retains successfully completed results. Failed images are identified in the image list. Changes to inference settings apply to the next analysis, not to the existing results.

For routine analysis, retain the recommended operating thresholds of **0.999 for measurability and 0.90 for centreline probability**. These are the settings selected and evaluated in the accompanying research article. Changing the thresholds changes which measurement locations are retained and can alter both local measurement errors and the resulting distributions. See **Fig. 6a–b** in the accompanying article (see [Citation](#citation)) for the trade-off between measurement retention and diameter and orientation errors. The frozen GAM correction is recommended with these operating thresholds. If the selected settings fall outside the supported GAM calibration, the application offers to run without GAM correction.

## 4. Review the predictions and select images for pooling

![Image preview showing the local diameter overlay, scale and exclusion information](images/image_preview.png)

*Image preview: diameter predictions over the original image, with the selected image and its measurement information below the preview.*

Click an image in the **Images** list. In **Image preview**, choose the required layer:

| Layer | Interpretation |
| --- | --- |
| Original image | Input image before inference. |
| Diameter (px) | Predicted local fibre diameter in pixels. |
| Orientation (°) | Predicted local axial in-plane fibre orientation. |
| Measurability | Predicted support for measuring the fibre geometry from the visible image. |
| Centreline | Predicted fibre centreline. |

Use the mouse wheel to zoom around the pointer and drag with the left mouse button to pan. Double-click the preview to switch between fit-to-window and 100% magnification. Zoom controls are also available above the image.

### Measurements outside the supported diameter range

Below the preview, the application reports the number of retained non-maximum-suppressed (NMS) centreline points used for the histograms. A separate line reports points above 250 px, their count percentage and the corresponding projected-length percentage. Any nonzero excluded count is highlighted in red.

The excluded projected-length fraction is particularly important because the primary distributions are weighted by projected fibre length. A substantial excluded fraction indicates that the distribution describes only part of the fibre population. Inspect the image and consider analysing representative fields at a more suitable magnification. A low excluded fraction alone does not establish that the predictions are accurate.

### Include or exclude images

All successfully analysed images are initially included in the pool. Select an image and click **Exclude from pool** to remove it from the pooled histograms, or **Include in pool** to restore it. Double-clicking an image in the list or pressing Space also toggles inclusion. The application retains the predictions; there is no need to run inference again after changing the pool.

The pooled distributions combine measurement contributions across included images; they are not an arithmetic average of individually normalised image histograms. Review and document exclusions before exporting the final results.

## 5. Diameter histogram

Open **Histograms** and choose **Diameter** under **Distribution**.

![Diameter histogram with GAM correction, adjustable axes and full-distribution statistics](images/diameter_histogram.png)

*Diameter histogram: the left panel defines the displayed range, units and bin width; the full-distribution statistics are shown below the plot.*

### Pixel calibration and display units

Set **Pixel size** to the physical length represented by one image pixel. Select its unit using **Calibration** (`nm/px` or `µm/px`), then select the desired **Display units** (`px`, `nm` or `µm`). Calibration is optional when using px, but a positive value is required for physical units.

If a 1 µm scale bar spans 250 pixels in the original image, the pixel size is 0.004 µm/px, or 4 nm/px. Enter either of these equivalent values with the corresponding calibration unit. The maximum display range is then 250 px = 1 µm = 1000 nm. Calibration changes the units of the reported diameters; it does not change the local image predictions.

### Histogram controls

| Control | Default | Description |
| --- | --- | --- |
| X min | 0 px | Lower display boundary. |
| X max | 250 px | Upper display boundary, capped at 250 px or its physical equivalent. |
| Bin width | 1 px | Width in the selected display units; must be positive and cannot exceed X max − X min. |
| Y max | Auto | Leave blank for automatic scaling, or enter a probability greater than 0 and at most 1. |
| Overflow bin | On | Displays the supported tail at or above X max as an additional final bar. |
| Apply GAM correction | On, when available | Displays the GAM-corrected rather than observed diameter distribution. |

The last regular bin may be narrower if the range is not an exact multiple of the requested bin width. Up to 5,000 bins are supported. Changing display units converts the existing axis limits and bin width. The preview updates automatically after valid edits; **Update preview** can also force a redraw. Leave Y max empty for automatic scaling. Invalid or incomplete entries do not replace the last valid settings.

### Probability and overflow

The vertical axis shows **relative probability per bin**, not absolute frequency or probability density. The full supported distribution is normalised to a total probability of 1.

When X max is below the calibrated upper limit, an enabled overflow bin combines the remaining probability from X max through 250 px into one additional bar, labelled `≥ X max`. At the full 250 px boundary, the last regular bin includes exactly 250 px and no overflow bin is necessary. Values above 250 px are excluded from the analysis rather than added to overflow.

When overflow is disabled, the tail is hidden rather than removed from the underlying distribution. Values below X min are likewise hidden. The probabilities of visible bins are **not renormalised**. The information below the plot reports the displayed and hidden fractions. A manual Y max can also clip bar heights without changing the saved probabilities or the statistical results.

For example, if 12% of the probability lies above X max and no probability is below X min, the visible histogram sums to 0.88 when overflow is off and 1.00 when overflow is on.

### GAM correction

The primary diameter distribution represents projected fibre length rather than a count of individual fibres. Restricting measurements to image-supported locations can preferentially underrepresent some diameter classes. FibreMorphNet uses a frozen generalised additive model (GAM) to estimate the diameter-dependent retention and reweight the observed pooled diameter distribution.

Use the GAM with the recommended inference thresholds (measurability 0.999; centreline 0.90). The GAM operates on the original 1 px grid with its calibrated image-level observables. It is not retrained on the user's images. The correction factors are assigned to individual unrounded diameter predictions according to their native 1 px bin, together with the original geometric projected-length weights. The resulting weighted values can be regrouped into arbitrary physical bins without changing the native GAM calculation. GAM changes the statistical contribution of a retained measurement, not its predicted diameter. It cannot recover an entirely missing diameter class or identify individual hidden fibres.

Disable **Apply GAM correction** to view the observed projected-length distribution. Changing the included images changes the pooled GAM calculation; changing the display units, axes or bin width does not.

### Diameter statistics

| Statistic | Meaning |
| --- | --- |
| Mean | Projected-length-weighted mean diameter. |
| SD | Population standard deviation of the diameter distribution. |
| Median | 50th percentile. |
| Q1 | 25th percentile. |
| Q3 | 75th percentile. |
| IQR | Interquartile range (Q3 − Q1). |

These six statistics are computed from the **full native 1 px distribution**, using bin centres and first-crossing quantiles, with the active GAM setting. They are then converted to the selected physical unit using the pixel size. They are not recomputed from the displayed binning or from only the visible interval. Changing the axes, overflow or displayed bin width therefore does not change them. Values can be copied directly from the read-only fields below the plot.

## 6. Orientation distribution

Select **Orientation** under **Distribution**.

![Orientation rose diagram with radial probability labels and axial order statistics](images/orientation_rose.png)

*Orientation rose: the axial distribution is mirrored through 180° for visualisation, with S₂, S₄ and the corresponding axes beneath the plot.*

| Control | Default | Description |
| --- | --- | --- |
| Plot type | Rose diagram | Switch between the polar rose and a conventional histogram. |
| Bin width (°) | 5° | Positive angular bin width up to 180°; fractional widths are supported. |
| Radial / Y max | Auto | Leave empty for automatic scaling or set a probability limit in (0, 1]. |

Orientation is **axial**, not directional: 0° and 180° represent the same fibre axis. The angle increases clockwise from the horizontal image x axis. The rose displays the axial distribution mirrored across 180°, while the CSV retains only the original 0–180° distribution, normalised to 1. Sector areas are proportional to probability; the radial tick values represent probability at the nominal bin width. The conventional histogram shows probability per bin directly.

The orientation distribution uses the original geometric projected-length weights. It is **not GAM-corrected**. Its native grid has a 1° bin width, regardless of the user's plot settings.

### Orientation statistics

An ordinary arithmetic mean of angles is inappropriate for axial orientation (for example, 1° and 179° are nearly parallel). Instead, the application reports the magnitudes and phases of the second and fourth axial Fourier moments, calculated from the full native 1° probability distribution.

For bin centres θ and corresponding normalised projected-length probabilities p, let Mₙ = Σ p exp(i n θ), with angles expressed in radians. Sₙ = |Mₙ| and the corresponding axis is arg(Mₙ)/n, wrapped into its axial period.

| Statistic | Range | Interpretation |
| --- | --- | --- |
| S₂ | 0–1 | Strength of second-order axial alignment. Near 1 indicates strong alignment along one axis; near 0 indicates little resultant second-order alignment. |
| S₄ | 0–1 | Strength of fourth-order alignment. Helps identify orthogonal or other fourfold structure in combination with S₂. |
| Preferred axis (°) | 0–180°, excluding 180° | Axis of the second-order moment; reliable only when S₂ is sufficiently large. |
| Fourth-order axis (°) | 0–90°, excluding 90° | Axis of the fourth-order moment; reliable only when S₄ is sufficiently large. |

Typical idealised cases:

| Fibre arrangement | S₂ | S₄ |
| --- | --- | --- |
| Uniform in-plane orientation | Near 0 | Near 0 |
| Perfect alignment along one axis | Near 1 | Near 1 |
| Equally populated perpendicular fibre axes | Near 0 | Near 1 |

A small moment means its corresponding axis is unstable or undefined. The GUI flags weak moments below 0.1. This is an interpretation aid, not a significance test. S₂ and S₄ alone do not uniquely identify all possible orientation distributions, so inspect the rose or histogram alongside the numerical values. All angles refer to the image plane, not to three-dimensional orientation.

## 7. Save and export results

Click **Save results**. Choose the output types, then click **Choose output folder…** and select a parent directory. A new results subfolder is created for each export. Both diameter and orientation are exported according to their respective histogram settings, regardless of which distribution is currently open.

The export dialog is shown after analysis, so you can select the output formats without repeating inference. Statistics and analysis reports are always saved. Select only the additional outputs you need.

| Export option | Default | Purpose |
| --- | --- | --- |
| Histogram plots (PNG) | On | Ready-to-view raster plots. |
| Histogram plots (editable SVG) | Off | Vector plots for publication or editing. |
| Histogram tables (CSV) | On | Numerical bin boundaries and probabilities matching the configured histograms. |
| Native 1 px / 1 degree tables (CSV) | Off | Internal distributions on the native grids, including the GAM retention curve when available. |
| Additional native histogram plots | Off | Plots of the native distributions. |
| Native and user-selected histogram arrays (NPZ) | Off | Numerical arrays for Python analysis. |
| Raw diameter and orientation measurements + weights (CSV) | Off | Individual unrounded measurements and their weights. |
| Also export histograms and statistics for individual images | Off | Per-image histograms and statistics in addition to the pooled results. |
| Additional NMS point-count distribution | Off | Unweighted point-count distribution for diagnostic comparisons. |
| GAM retention-factor plot | Off | Diagnostic plot of the frozen GAM retention estimate. |
| Measurable-region overlays (PNG) | On | Prediction overlays used for visual quality control. |
| Full prediction-map montages (PNG) | Off | Complete prediction-map figures. |
| Full prediction-map overlays (PNG) | Off | Complete prediction overlays. |
| Full prediction maps (NPZ) | Off | Numerical prediction maps. |
| Include embeddings in prediction NPZ | Off | Optional instance embeddings; requires prediction NPZ export. |

PNG and SVG can be selected independently. Native plots and the GAM diagnostic plot require at least one plot format. Raw measurement CSV and full prediction NPZ files can be large. Image outputs cover all successfully analysed images, including images excluded from the pool. Pooled histograms and raw measurements include only the selected images. Optional individual-image GAM corrections are evaluated independently for each image, not with the pooled correction.

### Main result files

The main scientific results are located in `histograms/pooled/`:

| File | Contents |
| --- | --- |
| `diameter_statistics.csv` | Mean, SD, median, Q1, Q3, IQR for the active GAM setting, in px and the selected physical unit (if applicable). Always saved. |
| `orientation_statistics.csv` | S₂, S₄, preferred axis and fourth-order axis. Always saved. |
| `diameter_histogram.csv` | Diameter bin limits, probabilities, unit, overflow and GAM status. If requested. |
| `orientation_histogram.csv` | Axial angular bin limits and probabilities. If requested. |
| `diameter_histogram.png` / `.svg` | Configured diameter plot in the selected format(s). |
| `orientation_histogram.png` / `.svg` | Configured rose diagram or orientation histogram. |
| `diameter_histogram_1px.csv` | Optional native diameter data. |
| `orientation_histogram_1deg.csv` | Optional native orientation data. |
| `GAM_retention_curve_1px.csv` | Optional native GAM retention values when available. |
| `raw_measurements.csv` | Optional individual measurements, coordinates, geometric and GAM weights. |
| `histogram_manifest.json` | Calibration, binning, axis limits, GAM status, probability coverage and statistical conventions. Always saved. |

For a pooled analysis, use the two statistics tables as the main summary results. If individual-image histograms are requested, the tables also contain per-image rows with the corresponding scope and inclusion status. The selected physical unit is reported alongside px in the diameter table; orientation is reported in degrees. The root output folder also includes the following reports:

- `image_selection.csv`: images and pool membership, including failures or skipped images.
- `diameter_exclusion_report.csv` and `.txt`: measurements excluded from the supported diameter range and associated projected-length fractions.
- `prediction_summary.csv` and `prediction_manifest.csv`: image-level diagnostic summaries and paths to prediction outputs.
- `inference_config.json`: inference parameters and export choices for reproducibility.

## 8. Use the raw measurements in other software

Enable **Raw diameter and orientation measurements + weights (CSV)** to obtain one row per retained, supported NMS centreline measurement in the included image pool. The file preserves unrounded diameter and orientation values, including measurements hidden by the current display range.

| Column(s) | Meaning |
| --- | --- |
| `source_image`, `sample_index` | Source image and measurement identifier. |
| `x_px`, `y_px` | Zero-based column and row of the measurement in the image. |
| `diameter_px` | Original unrounded predicted diameter in pixels. |
| `diameter_nm` or `diameter_um` | Physical diameter, included when the corresponding physical unit is selected. |
| `native_diameter_bin_start_px` | Original 1 px diameter class. |
| `orientation_deg`, `orientation_bin_start_deg` | Unrounded axial orientation and native 1° class. |
| `geometry_weight` | Native geometric projected-length weight. |
| `orientation_probability` | Normalised contribution to the orientation distribution, independent of GAM. |
| `gam_mass_ratio`, `gam_corrected_weight` | Native corrected-to-observed diameter mass ratio and combined geometric/GAM weight. |
| `observed_probability`, `gam_corrected_probability` | Normalised contributions to the observed and GAM-corrected diameter distributions. |
| `active_weight`, `active_probability`, `active_gam` | Contribution and weight for the selected diameter distribution and its GAM status. |

GAM-specific values are empty when the correction is unavailable. Use the appropriate probability column to reconstruct distributions: sum `active_probability` in the desired diameter bins, or sum `orientation_probability` in angular bins. These probabilities are already normalised over the full included pool. Do not apply a second GAM correction or normalise only the visible subset if you want to reproduce the application's probability convention.

### File format

The CSV histogram, raw measurement and statistics tables are encoded as UTF-8 with a byte order mark (BOM), use semicolons (`;`) as column separators and decimal points for numerical values. Import them into your analysis software with the corresponding delimiter and decimal settings. The physical diameter column is present only when a physical display unit is selected. Unavailable values may be empty. The raw export represents the included measurement pool, not the current visual axis limits. To reproduce the native diameter statistics, use the internal 1 px histogram and its bin centres rather than statistics computed directly from the unrounded values.

## 9. Practical notes and troubleshooting

| Situation | What to check |
| --- | --- |
| No images found | Select the folder that directly contains supported image files. |
| CUDA unavailable | Use Auto or CPU, or install a compatible CUDA-enabled PyTorch build (see [CUDA setup](CUDA.md)). |
| Missing model weights | Check the bundled model in your installed package or select the correct checkpoint in Settings. |
| Physical units cannot be selected | Enter a positive pixel size and choose its calibration unit. |
| GAM correction unavailable | Check that the supported inference thresholds, frozen calibration and supported measurements are present. |
| Many measurements exceed 250 px | Review the excluded projected-length fraction and consider a more suitable acquisition magnification. |
| Histogram probability sums to less than 1 | Check X min, X max and overflow; out-of-view probability is deliberately not redistributed. |
| No clear preferred axis | Examine S₂/S₄ and the full orientation distribution; moment axes are unreliable for weak alignment. |
| Large batch or export | Ensure sufficient RAM and temporary disk space. Use only the export options needed. |

Temporary inference data are cached on disk so that different export options can be selected without rerunning inference. Save the required results before starting a new analysis or closing the application. The temporary cache is removed when the analysis is closed normally.

## Citation

Please cite [FibreMorphNet: automated measurement of nanofibre diameter and orientation in SEM images](https://doi.org/10.1016/j.polymertesting.2026.109491) (*Polymer Testing*, 2026, 109491) when using the method to evaluate fibre morphology. See Fig. 6a–b of the article for the evaluation of operating thresholds and their influence on retained measurements and local errors. The [companion dataset](https://doi.org/10.48700/ymtft-h9x88) provides research data and model provenance. For reproducible analysis, record the software version, image preparation, pixel size, selected fields, inference thresholds and GAM setting alongside the exported results.
