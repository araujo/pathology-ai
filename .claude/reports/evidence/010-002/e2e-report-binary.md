# Research project report: synthetic-binary@1

> ENGINEERING EVIDENCE ONLY: not a scientific result. Research use only; not a validated diagnostic or biomarker model.

- Execution status: **engineering**
  - the project declares intended_use: engineering
  - the encoder is a synthetic fixture (random weights): embeddings carry no biological meaning
- Project configuration: `pai-projcfg-ce0bcdebf9021fafc60b47e31d928552`; science: `pai-science-9d852b5e7bb927df6a59b53fbebe21cf`
- Experiment: `pai-milexp-439b91b0825ac1a83de4750a15666163`; checkpoint `pai-milckpt-2e17d1521588c7ef1b9aa71395dbcf46`
- Dataset: `synthetic-breast@1` (`945a7e43b78fa8cc…`), bound `pai-bound-b66124372f1ede745f304b600c500cc7`
- Patient identity: `declared`
- Metric unit: **slide**. predictions and metrics are slide-level: one prediction per slide; no patient-level prediction or metric is computed
- Split: `official-test+group-stratified@1` (`pai-split-7b8bc1f5ccf5d8caef89c84198b88906`); test partition: official
- Model selection: `validation_loss` on validation. model selection and early stopping use the validation partition only; the test partition is never used for selection, early stopping, hyperparameter tuning or threshold choice; the decision rule is fixed by the task type

## Test population

- Official test slides: 6 (membership `437791aa7654c7cb…`)
- Evaluated test slides: 4
- Not evaluated: 1 missing label, 1 excluded value, 0 outside the filters

## validation (4 slides, slide-level)

| Metric | Value |
|---|---|
| auroc | 1.0000 |
| balanced_accuracy | 1.0000 |
| accuracy | 1.0000 |
| loss | 0.0003 |

Classes ['negative', 'positive']; confusion matrix [[2, 0], [0, 2]]

## test (4 slides, slide-level)

| Metric | Value |
|---|---|
| auroc | 1.0000 |
| balanced_accuracy | 1.0000 |
| accuracy | 1.0000 |
| loss | 0.0002 |

Classes ['negative', 'positive']; confusion matrix [[1, 0], [0, 3]]

## Limitations

- synthetic dataset: generated images and invented labels
- official test partition: 4 of 6 slide(s) are evaluated in this task (1 missing label, 1 excluded value, 0 outside the filters); test metrics describe that subset, not the whole official test partition
- synthetic engineering example: no biological, scientific or clinical meaning

## Isolation

artifact isolation is enforced by the framework inside one researcher instance (path confinement, ownership markers, write-once artifacts, private locks); it is not operating-system security isolation, and nothing coordinates GPUs or storage between researchers
