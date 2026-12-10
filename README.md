# Dual-Branch Operator for Network Dynamics

This repository contains code for pretraining a dual-branch neural operator on network dynamical systems and adapting it to downstream systems. The two branches model node self-dynamics, \(f(x_i)\), and pairwise interaction dynamics, \(g(x_i,x_j)\).

## Repository contents

- `NP_FoundationModel_multidim_trainonexist_new_hypernet_multidim.py` implements pretraining.
- `NP_FoundationModel_multidim_test_nonorminandout_oneNODE_new_hypernet_NEW.py` contains downstream evaluation and fine-tuning utilities.
- `run_decay_diffusion_full.py` runs the decay-diffusion downstream workflow.
- `data/dataset_dim=1_22000.csv` and `data/dataset_dim=2_6000.csv` contain the one- and two-dimensional equation libraries.
- `configs/Simulation_config.yaml` contains simulation settings, including graph and time-grid configuration.
- The downstream scripts expect the pretrained checkpoint `saved_model_train_on_exist_oneNODE_new_hypernet_NP_multidim_11sys+3sys.pkl`. It is approximately 2.29 GB and is excluded from Git. Download it from the project model release and place it at the repository root before running downstream evaluation. **Model download URL: to be added before publication.**
- `transformer_sr/` contains the symbolic-regression component used by the project.

## Pretraining data and procedure

The equation libraries contain 22,000 one-dimensional and 6,000 two-dimensional equation records. The training configuration sets the default number of epochs to 500 and batch size to 32.

For each record in an epoch, the training code samples one graph topology for its batch, samples initial states for the graph nodes, and numerically integrates the resulting coupled system. It retries a failed simulation with newly sampled initial states up to five times. The trajectories are generated during training rather than stored as a fixed trajectory dataset. If every equation record succeeds in every epoch, the upper bound is 14 million generated trajectories across both libraries (11 million from the one-dimensional library). Actual counts are lower when simulations fail after retries. The five topology types are sampled across batches; each equation is not systematically simulated once under every topology.

By default, integration settings are `t = 0` to `1` with an output interval of `0.01` for the common equation types. Some equation classes override these settings in the training code.

## Environment

The scripts require Python and the packages imported by the project, including PyTorch, NumPy, pandas, SciPy, scikit-learn, Hydra, `torch-scatter`, `torchdiffeq`, `adamod`, and tqdm. Matplotlib is used for plots. Install compatible versions of PyTorch and `torch-scatter` for your CUDA or CPU environment. This repository currently does not include a pinned `requirements.txt` or Conda environment file.

## Running pretraining

From the repository root, run:

```bash
python NP_FoundationModel_multidim_trainonexist_new_hypernet_multidim.py
```

The entry point uses Hydra configuration `configs/Simulation_config.yaml`. It reads the two CSV equation libraries and saves checkpoints and evaluation plots in the working directory.

## Downstream adaptation

`run_decay_diffusion_full.py` loads the pretrained checkpoint and runs the decay-diffusion example in two stages:

1. Fine-tune the self-dynamics and interaction-dynamics branches against derivative targets from the selected equations.
2. Fine-tune against observed states by integrating the predicted dynamics on the downstream graph.

Each stage defaults to 10 optimization epochs. The values can be overridden with Hydra options, for example:

```bash
python run_decay_diffusion_full.py derivative_epochs=10 trajectory_epochs=10
```

The downstream script also invokes `screen_pretrain_knowledge_eq.py` for equation screening. Its input data, checkpoint, and output paths must be available from the repository root.

### Pretrained checkpoint verification

The checkpoint used in the current workspace has SHA-256 `ABBFCAA5C0233A0BC52F7D001D3A1243526AEF252991BA628D331CF01A9C50AF`. After downloading the checkpoint, verify it on Windows PowerShell with:

```powershell
Get-FileHash .\saved_model_train_on_exist_oneNODE_new_hypernet_NP_multidim_11sys+3sys.pkl -Algorithm SHA256
```

The published download must match this hash. If the checkpoint is regenerated, update the hash and download location together.

## Notes on reproducibility

Generated trajectories depend on random topology and initial-state sampling. For reproducible runs, set the random seed and record the configuration, software versions, and checkpoint used. The epoch and trajectory figures above describe the current default code configuration, not a measured count of successfully integrated trajectories.

## Acknowledgments

The `transformer_sr/` component includes the Neural Symbolic Regression That Scales code and its accompanying license. Refer to `transformer_sr/README.md` and `transformer_sr/LICENSE` for its upstream documentation and license terms. Add the license and citation details for the main project before public distribution.
