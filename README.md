# SCAD

**Making Failure Diagnosis Robust to Software Changes in Online Service Systems**

IEEE/ACM International Conference on Software Engineering (ICSE 2027)

SCAD localizes faulty components and classifies failures in online service
systems. Software changes can shift metric distributions even when the system
is healthy. SCAD aligns these distributions on the data plane and uses
contrastive learning to group failures of the same type on the model plane.

![SCAD overview. Change-aware distribution adaptation aligns metrics before graph-based diagnosis. Contrastive failure clustering guides training.](assets/scad-overview.png)

## Repository

- [SCAD](SCAD/) contains the diagnosis model, training objectives, and evaluation metrics.
- [failure_dependency_graph](failure_dependency_graph/) loads graphs and splits failure cases.
- [failure_instance_feature_extractor](failure_instance_feature_extractor/) and [metric_preprocess](metric_preprocess/) prepare model inputs.
- [exp](exp/) and [scripts](scripts/) contain the experiment entry points and launchers.
- [Data guide](data/README.md) describes the public archives and the inputs required for each experiment.

## Inspect the public data

Download the archives from [Zenodo](https://zenodo.org/records/21187646).
Dataset A contains confidential cloud-provider data. The public datasets cover
Train-Ticket with software changes (B), a production system (C1 and C2),
and Train-Ticket without software changes (D).

To check B before extraction, run the following command from the repository
root. It uses only the Python standard library and reads three text files.

```bash
python3 scripts/inspect_change_data.py B.zip
```

The archive contains 110 pre-change and 50 post-change failures.
Of the 20 recorded change windows, 18 contain failures. Use `--json`
to export the counts and check which model inputs are present.

## Run the diagnosis model

The training code uses the PyTorch 1.11, DGL 0.8 and PyTorch Lightning 1.6
APIs. Use a Python 3.8 environment with compatible PyTorch and DGL builds.
Install Graphviz and its development headers before installing PyGraphviz.
The [runtime dependencies](requirements-diagnosis.txt) list the Python packages
used for the C1 check. The original [requirements.txt](requirements.txt)
also includes packages for exploratory analyses.

```bash
# In a Python 3.8 environment with PyTorch 1.11 and DGL 0.8 installed
python -m pip install "pip<24.1"
python -m pip install -r requirements-diagnosis.txt
bash scripts/smoke_test_c1.sh C1.zip
```

This CPU check trains a model, selects a checkpoint on validation data, and
writes test predictions to `output/smoke/`. It reads the CSV and YAML files
directly from the C1 archive. To run the regular experiments, extract
the datasets and specify their directories explicitly.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DGLBACKEND=pytorch
unzip C1.zip -d data
unzip C2.zip -d data
unzip D.zip -d data
GPU=0 bash scripts/run_failure_diagnosis.sh C1 C2 D
```

Pass a single directory name, such as `C1`, to run one dataset.
Each invocation reports root cause localization (A@1, A@3, A@5, and MAR)
and failure classification (precision, recall, and F1). Logs and checkpoints
are written under `output/`. The paper reports results across ten runs.

### Diagnosis after software changes

The change experiment takes **precomputed adapted metrics** as input. The
public B archive supports the metadata check above. Running the model also
requires the adapted metrics and a compatible failure dependency graph.
See [Dataset B](data/README.md#dataset-b) for the files and cache behavior.

```bash
GPU=0 bash scripts/run_software_change_adaption.sh B /path/to/adapted_metrics.pkl
```

## Citation

```bibtex
@inproceedings{xu2027scad,
  author    = {Longlong Xu and Xiaohui Nie and Zeyan Li and Zhe Xie and
               Yuhe Liu and Xidao Wen and Yongqian Sun and Shenglin Zhang and
               Yanbiao Li and Dan Pei},
  title     = {Making Failure Diagnosis Robust to Software Changes in Online Service Systems},
  booktitle = {Proceedings of the IEEE/ACM International Conference on Software Engineering (ICSE)},
  year      = {2027}
}
```

## Contact

For questions about the paper, contact [Xiaohui Nie](mailto:xhnie@cnic.cn),
the corresponding author.

## Acknowledgments

This work is supported by the National Key Research and Development Program of
China (No. 2024YFB4505903), and the Cyber Security and Informatization Project
of the Chinese Academy of Sciences (Grant No. CAS-WX2026GC-23).
