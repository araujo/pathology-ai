# Research project report: synthetic-multiclass@1

> ENGINEERING EVIDENCE ONLY: not a scientific result. Research use only; not a validated diagnostic or biomarker model.

- Execution status: **engineering**
  - the project declares intended_use: engineering
  - the encoder is a synthetic fixture (random weights): embeddings carry no biological meaning
- Project configuration: `pai-projcfg-9628964d3bb48bf2b40e5cddf42cae06`; science: `pai-science-75769b6a3709dc1a73515521d6a73ddf`
- Experiment: `pai-milexp-3ac11934739ad5bc1664a26bef67b442`; checkpoint `pai-milckpt-786b73018d96303e38135c707f0c2dd3`
- Dataset: `synthetic-lung@1` (`7f1dd5911bedf5d0…`), bound `pai-bound-ed6d2165a3df3189d0fb04ef537b4092`
- Patient identity: `slide_is_patient`
- Metric unit: **slide**. predictions and metrics are slide-level: one prediction per slide; no patient-level prediction or metric is computed
- Split: `group-stratified@1` (`pai-split-7679c6eac1848b64e4fba256ed25b499`); test partition: generated
- Model selection: `validation_loss` on validation. model selection and early stopping use the validation partition only; the test partition is never used for selection, early stopping, hyperparameter tuning or threshold choice; the decision rule is fixed by the task type

## Test population

- No official test partition: the test partition was generated.
- Evaluated test slides: 6

## validation (6 slides, slide-level)

| Metric | Value |
|---|---|
| accuracy | 1.0000 |
| balanced_accuracy | 1.0000 |
| f1 | 1.0000 |
| loss | 0.2944 |

Classes ['adeno', 'squamous', 'normal']; confusion matrix [[2, 0, 0], [0, 2, 0], [0, 0, 2]]

## test (6 slides, slide-level)

| Metric | Value |
|---|---|
| accuracy | 1.0000 |
| balanced_accuracy | 1.0000 |
| f1 | 1.0000 |
| loss | 0.3061 |

Classes ['adeno', 'squamous', 'normal']; confusion matrix [[2, 0, 0], [0, 2, 0], [0, 0, 2]]

## Limitations

- synthetic dataset: generated images and invented labels
- patient identity not available: each slide is treated as its own patient, so patient-level leakage between partitions cannot be checked
- metrics computed from this binding are slide-level; with slide_is_patient they make no claim of patient-level independence between partitions
- synthetic engineering example: no biological, scientific or clinical meaning
- the test partition was generated from this dataset by group-stratified@1; it is not an official test set

## Isolation

artifact isolation is enforced by the framework inside one researcher instance (path confinement, ownership markers, write-once artifacts, private locks); it is not operating-system security isolation, and nothing coordinates GPUs or storage between researchers
