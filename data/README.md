# SCAD datasets

Extract the [Zenodo archives](https://zenodo.org/records/21187646) into this
directory. Each ZIP contains a top-level directory. Keep C1 and C2 separate
when running the experiments.

| Archive | Directory | Failure cases | Graph files |
| --- | --- | ---: | --- |
| B.zip | `B/` | 160 | Cached `FDG.pkl` only |
| C1.zip | `C1/` | 78 | `graph.yml` |
| C2.zip | `C2/` | 110 | `graph.yml` |
| D.zip | `D/` | 156 | `graphs/graph_<timestamp>.yml` |

Dataset A is confidential. The public archives contain 504 failures in total.

## Model inputs

- `faults.csv` records one failure per row. The `timestamp` is in Unix seconds.
  A semicolon separates multiple entries in `root_cause_node`.
- `metrics.norm.pkl` stores a pandas DataFrame with `timestamp`, `name` and
  `value` columns. A metric name has the form `<node>##<metric>`.
- `graph.yml` describes a shared failure dependency graph. For a changing
  topology, the loader accepts a graph per failure under `graphs/`.

Only load pickle files from a trusted source. The loader can reuse `FDG.pkl`
based on file modification times. When switching metric inputs, use a fresh
dataset directory with the original graph sources and a separate
`SCAD_CACHE_DIR`. Keep a copy of the original archive.

## Dataset B

The change boundary in `drift.txt` is 1709442000. Each entry in
`system_change.json` contains a label and a pair of Unix timestamps.
The `raw` entry records the reference period. A label can occur in multiple
windows. Count each window separately.

From the repository root, inspect the extracted files with

```bash
python3 scripts/inspect_change_data.py data/B --json
```

The script matches each post-change failure to one window by timestamp.
The 50 failures span 18 windows. Two other windows have no labeled failures.
The 110 pre-change cases include training and validation cases.

For the system size in Table II, count distinct raw metric names with
component names starting with `ts-` or `node`. These cover 134 components
and 4,251 raw metrics. The normalized file contains 4,250 of these metrics.
The omitted series is `node1##disk_average_read_wait_time`.

The diagnosis launcher reads `metrics.norm.detect.drift.mean.pkl` by default
and accepts an alternate adapted metric file as its second argument.
The archived `metrics.norm.pkl` contains the normalized metrics.
The adapted metrics and graph YAML sources are absent from this release.
Rebuilding the graph requires those sources. Preserve B's cached graph until
the sources are available.
