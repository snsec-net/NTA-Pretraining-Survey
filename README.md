# Pretraining for Network Traffic Analysis: study list

Data of the survey "Pretraining for Network Traffic Analysis: Trends, Limitations, and Future Directions" by Chaeyoung Lee and Seonghoon Jeong. We will add the reference of the paper here after its publication.

The survey counts 380 studies from 2014 to December 2026 that pretrain a model on network traffic. All values were recorded from the full text of each study.

| File | Content |
|---|---|
| `studies.csv` | One row per study: design of the pretraining and tests in its evaluation |
| `gain.csv` | 279 comparisons between a pretrained model and the same model trained from scratch, taken from 102 studies |
| `tables.py` | Recomputes Tables III and VI and the medians of Fig. 8 (`python3 tables.py`, no packages needed) |

## studies.csv

| Column | Meaning |
|---|---|
| `no`, `title`, `venue`, `year`, `doi`, `arxiv` | Bibliographic data. `year` is the year used in the counts. |
| `input` | What the model reads |
| `objective` | Pretraining objective |
| `corpus` | Whether the model is pretrained on the task data, on a separate corpus, or on both |
| `unit` | Learning unit |
| `use` | How the downstream task uses the pretrained model |
| `split` | How training and test data are separated. `random over flows` also covers splits over traces and splits described only by a ratio, e.g., 80:20. |
| `T1` | Compared with the same model trained from scratch |
| `T2` | Compared with and without suspected shortcut fields, e.g., addresses, ports, or server names. A study whose input never contains these fields is `no`. |
| `T3` | Tested on another network or dataset without training on its labels |
| `T4` | Tested on traffic captured after the training data, with the effect of time reported |
| `T5` | Compared with the same model trained from scratch on another network, on later traffic, or under another changed condition, without labels from the changed data |
| `classical_model`, `repeated_runs` | Compared with a classical model, repeated with several seeds or folds |
| `inference_cost`, `memory`, `classical_cost` | Reports inference time or rate, memory, and the same cost for a classical model |

Several values in one cell are separated by a semicolon. A test is marked `yes` even if the study meets its conditions only in part, and `no` also covers studies that do not describe it.

## gain.csv

`study` refers to `no` in `studies.csv`. Scores are percentages in the metric of the study, and `mixed` means that the study reports more than one metric. `same_training` states whether both models are trained for the downstream task in the same way.

## Corrections

If a study is missing or an entry is wrong, please open an issue with the title of the study and the section or table that shows the correct value.

## License

[CC BY 4.0](LICENSE)
