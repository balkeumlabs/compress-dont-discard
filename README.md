# Compress, Don't Discard

Code for **"Compress, Don't Discard: On-Device Signal-Quality Filtering Biases Federated Learning on Consumer Wearables"**
Eli Yune, Umer Majeed (Balkeum Labs), Mahesh Balan (Claremont Graduate University).
IEEE International Conference on Consumer Electronics (ICCE) 2027, Las Vegas.

## The finding

Wearables cannot upload every waveform window, so they drop the low-quality ones on the device.
In wrist PPG, motion both degrades the signal and raises heart rate, so a quality filter removes
the windows the model most needs. On PPG-DaLiA, dropping 70% of training windows at random costs
no measurable AUROC; dropping the same volume by quality costs 0.0449. The loss does not shrink
with more rounds, devices or data. Compressing every window instead of dropping the noisy ones,
at a quarter of the full upload volume, is better by +0.0801 AUROC (PPG-DaLiA) and +0.0749 (VitalDB).

## Reproduce

Python 3.12, CPU only (no GPU), about 50 minutes on a 12-thread desktop plus ~26 GB of disk for the raw data.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/reproduce.sh          # add --clean to rebuild everything from scratch
```

The script downloads both public datasets, runs every experiment with fixed seeds, and writes
the figures to `figures/` and every number quoted in the paper to `results/paper_numbers.json`
(also as LaTeX macros in `results/numbers.tex`).

## Data

Neither dataset is redistributed here; `scripts/reproduce.sh` fetches both. Sources, licences
and selection rules are in [`data/README.md`](data/README.md).

- **PPG-DaLiA** (UCI, CC BY 4.0): 15 subjects, wrist PPG, heart-rate labels from chest ECG.
- **VitalDB** (CC BY 4.0): the first 100 surgical cases with both finger PPG and an arterial line
  (`data/vdb_pairs.csv` lists the eligible cases).

## Layout

| Path | Contents |
|---|---|
| `src/config.py` | every constant, grid and seed |
| `src/sqi.py`, `src/admission.py` | signal-quality indices and quality-gated upload ("drop windows") |
| `src/codec.py` | lossy codec with measured byte counts ("drop bits") |
| `src/federated.py`, `src/correct.py` | FedAvg in numpy; Horvitz-Thompson reweighting |
| `src/phase2_*.py` | mechanism check: does the quality gate remove the positive class? |
| `src/experiments.py`, `src/exp_*.py` | the experiments (E1–E16) |
| `src/figures.py`, `src/paper_numbers.py` | figures and the numbers quoted in the paper |

All device behaviour is simulated; no wearable hardware was used.

## Citation

```bibtex
@inproceedings{yune2027compress,
  title     = {Compress, Don't Discard: On-Device Signal-Quality Filtering Biases Federated Learning on Consumer Wearables},
  author    = {Yune, Eli and Majeed, Umer and Balan, Mahesh},
  booktitle = {Proc. IEEE International Conference on Consumer Electronics (ICCE)},
  year      = {2027}
}
```

## License

MIT
