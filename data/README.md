# Data provenance

Both datasets are public and were obtained directly from their canonical sources on
**2026-08-08**. Neither is redistributed in this repository; `scripts/reproduce.sh`
fetches both.

## PPG-DaLiA (primary)

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset 495 |
| URL | `https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip` |
| Archive | 2 865 111 320 bytes (2.87 GB), integrity verified with `unzip -t` |
| Structure | **Nested** — the outer zip holds `data.zip` (2.86 GB) plus a readme; both must be extracted. Expands to ~23 GB |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Citation | Reiss et al., "Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks", *Sensors* 19(14):3079, 2019 |

**Contents used.** 15 subjects, each a Python pickle of ~1.4 GB. The pickles are
Python-2 era and **must** be loaded with `encoding='latin1'`.

| Key | Rate | Role |
|---|---|---|
| `signal/wrist/BVP` | 64 Hz | the transmitted waveform — censored and compressed |
| `signal/wrist/ACC` | 32 Hz | the artifact cause; used to explain and stratify, **never as a model feature** |
| `label` | per window | ground-truth heart rate, derived from chest ECG |
| `activity` | 4 Hz | 8 daily-life activities |
| `signal/chest/ECG` | 700 Hz | the independent reference channel the label comes from |

Windows follow the dataset's own grid: 8 s wide, 2 s shift. Every channel spans 9212 s for
S1 and the window count checks exactly: (9212 − 8)/2 + 1 = 4603.

**Record count after processing:** 64 697 windows across 15 subjects.

## VitalDB (secondary, external validity)

| | |
|---|---|
| Source | VitalDB open dataset, Seoul National University Hospital |
| API | `https://api.vitaldb.net/{track_id}` |
| Selection | Deterministic: of the 3 459 cases exposing **both** `SNUADC/PLETH` and `SNUADC/ART`, the first 100 by ascending case ID |
| Downloaded | 100 cases / 200 track files / 666 MB gzipped, 0 failures |
| Licence | CC BY 4.0; de-identified, IRB-approved public release |
| Citation | Lee et al., "VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients", *Scientific Data* 9:279, 2022 |

**Channel roles**, deliberately mirroring DaLiA so the label never derives from the channel
under study:

- `SNUADC/PLETH` (500 Hz) — the transmitted waveform, decimated to 50 Hz for modelling
- `SNUADC/ART` (500 Hz) — the independent reference: mean arterial pressure for the
  hypotension label, and arterial pulse rate as the objective signal-quality criterion

**Record count after processing:** 602 918 windows across 94 cases (6 of 100 skipped for
having no usable simultaneous arterial segment). Hypotension prevalence (MAP < 65 mmHg):
0.125.

### Two gotchas worth recording

- The metadata CSVs are **CRLF**. A track ID with a trailing `\r` produces an invalid URL
  and `curl` fails instantly with a spurious success.
- Waveform CSVs populate the `Time` column only in the first few rows; everything after is
  an implicit 500 Hz grid. Parse by row index, not by timestamp.

## Derived caches

Written under `data/proc/` by the pipeline and excluded from version control. All are
regenerable; none are inputs.

| Path | Contents |
|---|---|
| `dalia/S{n}_bvp.npy` | (n_win, 512) float32 windowed wrist PPG |
| `dalia/S{n}_acc.npy` | (n_win, 256, 3) float32 windowed accelerometry |
| `dalia/windows_sqi.parquet` | per-window heart rate, activity, 3 raw SQIs, validated composite, motion, on-device HR estimate and its error |
| `dalia/codec_grid.npz` | features and **measured** byte counts for all 32 codec settings |
| `vitaldb/{case}_pleth.npy`, `vitaldb/meta_sqi.parquet`, `vitaldb/grid.npz` | the same, for VitalDB |
