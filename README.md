# ConformalGNNandDimensionalityReduction
In this project we compare **Full Conformal Prediction (FCP)** and **Split Conformal
Prediction (SCP)** on transductive semi-supervised node classification with a Graph 
Convolutional Network (GCN) on citation networks Cora and CiteSeer. We also run the 
Cora experiments with lower-dimensional features produced by PCA or an
Autoencoder (AE).

The evaluation includes four nonconformity scores: Threshold (TPS), Adaptive
(APS), Regularized Adaptive (RAPS), and Diffused Adaptive (DAPS). Results
include empirical coverage, prediction-set efficiency, accuracy,
and runtime.

## Abstract
Graph Neural Networks (GNNs) are increasingly used in high-stakes applications such as drug discovery and traffic prediction, where reliable uncertainty quantification is essential. A popular framework for this is Conformal Prediction (CP), which receives the output of models and produces prediction sets with guaranteed coverage while demanding minimal assumptions. Its most common variant, Split Conformal Prediction (SCP), sets aside part of the labeled data for calibration. This is particularly costly for GNNs, which are often trained in semi-supervised settings where labels are scarce. Another variant, Full Conformal Prediction (FCP), uses all labeled data for training. It trains and evaluates the model on every test node with each possible candidate label, however the retraining of the model for all these combinations can be expensive. To the best of our knowledge, only SCP has been studied on GNNs so far. In this thesis, we compare FCP and SCP in terms of coverage and efficiency for transductive semi-supervised node classification with a Graph Convolutional Network (GCN) on citation networks Cora and CiteSeer. Both methods reach the target coverage, but when few labels are available, FCP produces larger prediction sets than SCP. Our results indicate that during retraining the GCN overfits to the candidate label assigned to the test node. The gap shrinks as more labeled data becomes available. We also find that reducing the feature dimension of Cora with principal component analysis or an autoencoder before training shrinks the gap even faster. Thus, FCP may not automatically be the better choice if labels are scarce: its benefit appears to depend on how stable the model is under retraining, which can be improved by more labeled data or a lower feature dimension.



## Repository layout

### `src/` - experiment code

The source directory contains the code to run the experiments: conformal
prediction methods and scores, GCN and Autoencoder models, model helpers,
dataset loading and splitting, feature transformations, and metric aggregation.
The sweep files coordinate these components and save experiment outputs.

- `src/main_sweep.py`, `src/main_sweep_pca.py`, and
  `src/main_sweep_autoencoder.py` run the standard, PCA, and AE experiment
  sweeps.
- `src/*_sweep.sh` contains the Slurm array-job scripts for the Cora, PCA, AE,
  and CiteSeer experiments.

### Results

- `results/`, `resultsPCA/`, and `resultsAutoencoder/` contain CSV output from
  the standard, PCA, and Autoencoder experiments. The CSVs
  include metrics for each run, aggregated metrics over the runs, and data-split details.

### Evaluation

- `evaluation/` contains notebooks for the evaluation and visualizations of the results of the experiments. 
  The numbered notebooks correspond to standard Cora, Cora with PCA, Cora with an Autoencoder, and standard CiteSeer, 
  matching the numbering of the Slurm scripts.

## Running experiments

The shell scripts are **Slurm/HPC job scripts**. They expect Slurm, the Python module specified in the scripts,
and a prepared Python environment archive. To run, submit `create_env.sh` from `src/` to build the archive, then 
submit the relevant sweep script with `sbatch` after the environment job completes
and creates `gnn-env-ramses.tar.gz`. For example:

```bash
cd src
sbatch create_env.sh
# After the environment job completes:
sbatch 1_Cora_GCN_sweep.sh
```

The scripts set experiment parameters and run the jobs as array tasks. The default
calibration ratios are 5%, 10%, 30%, and 50%. PCA and AE sweeps also vary the
feature or latent dimension. 

The Python files read configuration from environment variables (the scripts provide 
the standard settings). See the corresponding `main_sweep*.py` file when changing parameters. 
Result CSVs are written under the selected results folder, in its `csv/` subfolder. The job
scripts copy results from scratch storage back to the project directory when
the job finishes.

For running outside the supplied Slurm scripts, install the packages in
`src/requirements.txt` and install PyTorch and PyTorch Geometric versions
compatible with your system. Then set the environment variables required by
the selected sweep file before running it from `src/`. Dataset loading uses
PyTorch Geometric's Planetoid datasets.

## Environment

All experiments were run on CPUs (no GPU) on the HPC system RAMSES of the
University of Cologne, with four logical CPUs and 8 GB of memory per job, using:

- Python 3.12.3
- PyTorch 2.13.0+cpu
- PyTorch Geometric 2.8.0.post1
- the packages and versions listed in `src/requirements.txt`

## Evaluation

Open the relevant notebook in `evaluation/` to load result CSVs, aggregate
metrics, and create plots. Keep the results folder and its CSV files in the
expected repository locations so the notebook can find them. Notebooks also
save generated figures in the corresponding `evaluation/*_images/` folder.
