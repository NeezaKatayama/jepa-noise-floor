# Robustness of Contact Prediction in JEPA Latent Space Beyond the Training Horizon

[Paper](main.pdf) · [Zenodo v18](https://doi.org/10.5281/zenodo.25852456) · [Scope and analysis order](plan18.md) · [Research record](research-record.md)

## Reading the comparisons

- Section 3 compares encoding strategies after replacing the Push-T transition. [Table 1 data](../v13/frozen.csv) use an encoder with masks and geometric features and five paired initializations. Table 2 uses a separate matched convolutional network across three views with ten paired initializations. The comparison with a command-only classifier uses ordinary error on the same 3,600 mixed-policy windows. The two experiments have different architectures and remain separate.
- [Table 3](studies/endpoints.csv) compares predicted codes and actual final-frame codes on the same labels. [DINOv2 results](studies/dinostats.csv) include the command-only comparison and paired contrasts. Only the adapter and transition were trained in the DINOv2 experiment. The base transformer was frozen.
- [Table 10](studies/oned.csv) reports four matched one-dimensional seeds. It keeps a new step-nine head fixed at later horizons after transition replacement. The other one-dimensional results use twenty seeds.
- The [study guide](studies/README.md) covers the additional experiments, including the [readout pilot](studies/loss_rates.csv), [planning](studies/planningstats.csv), [FetchPush](studies/fetchstats.csv) and [expert-model comparison](studies/expert_comparison.csv). These are exploratory checks. No learned controller solved placement.
- Tables 4 and 5 use the same 300 starts and 16 candidate pushes for both scores. The [group estimates](overlap16.csv) separate a relative advantage over another score from the change in overlap since reset. Equation 2 weights the group gains by their observed shares. Table 6 uses 50 closed-loop starts.
- Section 6.3, Figure 1A and Table 9 compare three training rules for the one-dimensional task. The [new control](observed_input_20step.py) supplies ten observed inputs at training time. The unrolled model gets the first observation and feeds its predictions back. Each predicts the same ten targets per window. All methods forecast freely at test time. Figure 1B retains the two conditions actually tested without touch.
- [Per-seed counts](observed_input_20step.csv) and [paired contrasts](contrasts17.csv) distinguish the original nine-step test from step nine of the longer trajectories. Equation 3 compares growth in percentage points from step nine to step twenty on the latter. The short test and long test use independent episodes.

## Rebuild the figures, tables and PDF

From Zenodo, extract both ZIP files into one directory while preserving paths. In Git, use the checked-out directory structure. The source archive can build the manuscript on its own using pdfLaTeX, BibTeX, Latin Modern and microtype. The reproduction archive contains the model outputs and scripts. The small analysis below needs NumPy and Matplotlib. Run these commands from extension/v18.

    python paired16.py
    python vision17.py
    python horizon17.py
    bash build.sh
    (cd studies && python outcomes.py && python secondary.py && python summarize.py && python loss_summary.py && python verify.py)

[paired16.py](paired16.py) checks the original encoder and action contrasts and writes the overlap estimates. [vision17.py](vision17.py) uses 60 model logs and the fixed command classifier from the [matched visual study](https://doi.org/10.5281/zenodo.25839699). It regenerates the nine Table 2 rows, verifies positives by episode and checks the paired mask versus native RGB contrast against the archived results. The full visual training code and weights are available in that study.

[horizon17.py](horizon17.py) reads the 20 [observed-input runs](observed), the original nine-step controls and the [reference counts](../v13/counts.csv). It checks the original training loss and short-test error for each seed, then checks the long-test contact totals across all three methods. It rebuilds the two CSVs, Figure 1 and the rows for Table 9. The figure shows pointwise intervals for each mean. The contrasts use paired seed resampling.

## Refit the ten-observation model

Use the CPU environment in [requirements.txt](../v13/requirements.txt). The experiment locates the repository relative to its own file. No absolute path or downloaded checkpoint is required. From extension/v18 use a separate output directory to preserve the reference records.

    python -m pip install -r ../v13/requirements.txt
    python observed_input_20step.py --out replay
    python horizon17.py --input replay --out replay/analysis

The training script accepts a subset of seeds, for example `python observed_input_20step.py 0 1 --out replay`. The analysis requires all 20. The strict replay checks target the archived CPU environment. A changed numerical backend can affect the final loss or discrete predictions. Keep such a replay separate and investigate differences before comparing it with the recorded runs.

In observed_input_20step.csv, short9 counts mistakes on the original nine-action test, positiveH counts contacts in the long test at H, and each METHOD_fixedH column counts mistakes among n = 4,000 cases. Divide by 40 to obtain percent. In contrasts17.csv, difference_pp is the first method minus the second. Positive values favor the second. For growth rows we first subtract each seed's step-nine error from its step-twenty error.

## Earlier experimental records

For the original checks, run the following from extension/v13 in a fresh extraction using Python 3.13. The last command is optional and uses more CPU time. It regenerates the images, fits all 30 replacement transitions, repeats the choices and placement trials, and compares 36 files with the archived records. Different numerical libraries and hardware can affect exact replay.

    python -m pip install -r requirements.txt
    python audit.py
    python analyze.py
    python label_counts.py
    python tables.py
    python rgb_summary.py
    python leadplot.py
    python followup.py
    python posthoc.py
    python summary13.py
    bash verify13.sh

The [original study](https://doi.org/10.5281/zenodo.25838722) describes the earlier pilot, the main Push-T study and the one-dimensional experiments. The pilot, the earlier 200-start tests and the matched visual comparison are separate experiments.
