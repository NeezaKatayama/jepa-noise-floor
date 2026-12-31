# Robustness of Contact Prediction in JEPA Latent Space Beyond the Training Horizon

[Paper](main.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.25840657) · [Scope and analysis order](plan16.md) · [Research record](research-record.md)

This edition follows the [v13 study](https://doi.org/10.5281/zenodo.25838722). It keeps the crossed Push-T refits, action-selection tests and one-dimensional horizon comparisons. Section 4.2 analyzes the same 300 Push-T starts by initial overlap. The discussion cites the separate [matched visual comparison](https://doi.org/10.5281/zenodo.25839699). The training datasets, seeds and checkpoints underlying the main results are unchanged.

## Reading the comparisons

- Table 1 compares five pairs of frozen encoders in each of three transition refits. Equation 1 aggregates mistakes on nine windows per episode. See [seed errors](../v13/frozen.csv) and [paired differences](../v13/contrasts13.csv).
- Tables 2 and 3 use the same 300 starts and the same 16 candidate pushes for both scores. The [group estimates](overlap16.csv) separate a relative advantage over another score from the net change in overlap since reset. Equation 2 weights the unrounded group gains by their observed shares. Higher endpoint coverage need not imply a successful placement. Table 4 uses an independent evaluation of closed-loop control on 50 starts.
- Equation 3 measures the growth of contact error on the independent long trajectories. The two horizon measurements share episodes and the fixed classifier. The primary nine-step test uses a separate sample. See [per-seed counts](../v13/counts.csv) and [paired growth estimates](../v13/growth.csv).

## Reproduction

In the Git repository, use the existing directory structure. For an offline rebuild from Zenodo, extract both ZIP files to the same directory. The source archive alone can build the paper. The reproduction archive supplies the logs, model weights and scripts for auditing the estimates. The adjacent v13 directory contains the original experimental inputs. The v15 directory provides the numerical contrasts used in the discussion.

Run the following commands from extension/v16. Computing the new table requires Python 3 and NumPy. Building the paper uses pdfLaTeX, BibTeX, Latin Modern and microtype. The supplied figure can be used as is.

    python paired16.py
    bash build.sh

The script verifies the counts for the fresh observed-input transition, all 15 encoder contrasts, the long-horizon growth statistic, the matched visual comparison and the aggregate gain and interval from the original action bank. It regenerates overlap16.csv and overlaprows16.tex.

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

The tables created in extension/v13 can be compared with the corresponding files in extension/v16. The manuscript uses four separate samples for the pilot, the main Push-T forecast test, the 300-start action test and the 50-start placement test. The pilot, the earlier 200-start tests and the matched visual comparison are not extra initializations of the main study.
