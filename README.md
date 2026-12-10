# 11-785 project: ERM vs JTT on Waterbirds under label noise

## Setup

```bash
pip install -e ".[dev]"
```

Download the Waterbirds release from Sagawa et al. (2020), <https://downloads.cs.stanford.edu/nlp/data/dro/waterbird_complete95_forest2water2.tar.gz>, and extract it so that `data/waterbird_complete95_forest2water2/metadata.csv` exists. The training split should have 3498 / 184 / 56 / 1057 images in the landbird-land, landbird-water, waterbird-land and waterbird-water groups.

## ERM baseline

```bash
python -m wbjtt.train --data-root data/waterbird_complete95_forest2water2 \
    --out runs/erm_noise0.05_seed0 --noise-rate 0.05 --seed 0 \
    --lr 1e-3 --weight-decay 1e-4
```

Following Liu et al. (2021, Appendix A), training uses an ImageNet-pretrained ResNet-50, SGD with momentum 0.9, batch size 64 and 300 epochs, with no data augmentation. The defaults of `wbjtt.train` are JTT's hyperparameters (`lr=1e-5`, `weight-decay=1.0`), so for ERM we set the paper's tuned values, `--lr 1e-3 --weight-decay 1e-4` (Table 10). At 0% noise and seed 0, ERM reaches 69.3% test worst-group accuracy with these values and 31.8% with JTT's. The paper reports 72.6% for ERM.

`--noise-seed` defaults to `--seed`, so runs with the same seed and noise rate get the same flipped labels. Each run writes these files to its `--out` directory:

* `config.json` and `log.jsonl`: Hyperparameters and per-epoch training/validation metrics.
* `train_labels.npz`: Observed training labels and the flipped-label mask.
* `best.pt` and `last.pt`: Best checkpoint (by validation worst-group accuracy) and latest checkpoint (for `--resume`).
* `summary.json`: Final test metrics evaluated on `best.pt`.

## JTT identification run

JTT's Stage 1 needs an identification model trained with JTT's hyperparameters (the `wbjtt.train` defaults), so it is a separate run from the ERM baseline:

```bash
python -m wbjtt.train --data-root data/waterbird_complete95_forest2water2 \
    --out runs/id_noise0.05_seed0 --noise-rate 0.05 --seed 0 --save-epochs 60
```

## JTT

```bash
python -m wbjtt.jtt --erm-run runs/id_noise0.05_seed0 --id-epoch 60 --up-weight 100 \
    --epochs 60 --out runs/jtt_noise0.05_seed0
```

Stage 1 loads `epoch{T}.pt` from the identification run. The training examples this model misclassifies, judged against the observed (possibly noisy) labels, form the error set. Stage 2 trains a new model from the ImageNet-pretrained weights, with each error-set example repeated `--up-weight` extra times per epoch. The data path, noise rate and seeds come from the identification run. Other options are the same as in `wbjtt.train`. Besides the usual files, the run directory gets `error_set.npy` and `identification.json` (error-set size, number of flipped labels in it, and clean examples selected per group).

With upsampling, each Stage 2 epoch has `4795 + up_weight × |error_set|` images, several times an ERM epoch. With weight decay 1.0, every model collapses to a constant predictor after about 10k SGD steps, and later epochs are never selected. We therefore train Stage 2 for 60 epochs at `up_weight=100` and for about 20k steps at smaller up-weights; the paper uses 300 epochs.

For a quick timing or sanity check without downloading ImageNet weights, pass `--max-batches N --no-pretrained`.

## Report tables and figures

```bash
python -m wbjtt.report --runs runs --data-root data/waterbird_complete95_forest2water2 --out report
```

This aggregates all completed runs under `runs/` (averaging across seeds for each method and noise rate) and generates:

* `table_results.tex`: Test worst-group and average accuracy across methods and noise rates.
* `table_identification.tex`: Error-set size, flipped labels caught, minority recall, and landbird-on-land label balance.
* `table_groups.tex`: Test accuracy of every group, by noise rate and method.
* `curves.pdf`: Validation worst-group accuracy and training loss over SGD steps.
* `noise.pdf`: Test worst-group accuracy vs. noise rate.

Tables are written as LaTeX `tabular` bodies. To report on a subset, pass run directories to `--runs`. For seed 0 only:

```bash
python -m wbjtt.report --runs runs/erm_noise*_seed0 runs/jtt_noise*_seed0 \
    --data-root data/waterbird_complete95_forest2water2 --out report
```

The tables and figures in the final report were generated with these two commands. The second one also includes the up-weight ablation runs (`_up5`, `_up20`):

```bash
python -m wbjtt.report --runs runs/erm_noise*_seed[012] runs/jtt_noise*_seed[012] \
    --data-root data/waterbird_complete95_forest2water2 --out report
python -m wbjtt.report --runs runs/erm_noise*_seed[012] runs/jtt_noise*_seed[012] \
    runs/jtt_noise*_seed[012]_up5 runs/jtt_noise*_seed[012]_up20 \
    --data-root data/waterbird_complete95_forest2water2 --out report/ablation
```

## Tests

```bash
pytest
```
