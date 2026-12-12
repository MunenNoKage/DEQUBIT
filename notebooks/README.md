# Notebook conventions

Naming: `NN-kebab-case-name.ipynb`, numbered in the order you would read them.

1. **A notebook is a narrative, not the source of truth.** Code used more than once
   belongs in `src/dequbit/`, and the notebook imports it.
2. **Every notebook opens with Goal / Input / Conclusion.** The Conclusion is written
   **after** the analysis, once you know what the results say.
3. **`Restart & Run All` before committing.** A notebook that does not run cleanly top
   to bottom does not get committed.
4. **Outputs are committed**, so plots and tables are visible on GitHub without
   re-running anything. `.pre-commit-config.yaml` ships an `nbstripout` hook, disabled
   by default to match this convention; enable it if merge conflicts outweigh the
   benefit.
5. **Notebooks and git merges do not mix.** One notebook, one author, at a time.
6. **Colab.** Each notebook carries an "Open in Colab" badge that opens it with its
   committed outputs. Running `01` and `04` needs the dataset in `data_v5/` (`make
   data`), and `04` also the trained models in `models/`; `02` and `03` read only the
   metrics files in `results/`.

| Notebook | Owner | Content |
|---|---|---|
| `01-data-exploration` | Kateryna Suchok | Dataset v5: sizes, noise by number of qubits and circuit family, oracle, device calibration |
| `02-baseline-model` | Kateryna Suchok | Classical baselines on the validation circuits: by size, by family, fitted parameters |
| `03-model-comparison` | Kateryna Suchok | Shared scorer and MLP against the best baseline on validation and test circuits, inference modes, Clifford circuits up to 112 qubits |
| `04-error-analysis` | Kateryna Suchok | Where the correction helps and where it fails: families, single circuits, ablations, unseen families |
