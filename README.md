# OMGGL-FC

Official MATLAB implementation of **Robust Clustering via Ordered Multi-Granularity Graph Learning and Fuzzy Consensus**.

Ruihui Xu, Mingjie Cai, and Xiuyuan Guo

Manuscript in preparation.

OMGGL-FC tracks how the relative weights of shared neighbors change as neighborhoods grow. It uses cross-scale affinity curvature to learn a global graph and a weight for each scale. It then combines the weighted local fuzzy partitions with the global partition and refines the consensus on the learned graph.

## Requirements

Tested with MATLAB R2025b. No additional MATLAB toolboxes are required.

## Quick start

Download or clone this repository and set the MATLAB current folder to the repository root, where [demo.m](demo.m) and [PP.mat](PP.mat) are located. Run the Palmer Penguins example with

```matlab
demo
```

The demo standardizes the four features, clusters the observations and reports accuracy (ACC), normalized mutual information (NMI) and the adjusted Rand index (ARI). In the MATLAB desktop, it also plots the clusters and scale weights.

To return the fit without opening a figure, run `[labels, U, info] = demo(false);`. Use `demo(true)` to request a plot in batch mode.

The default run uses seed 1 and gives the following results on MATLAB R2025b.

| Dataset | Samples | Features | Clusters | ACC (%) | NMI (%) | ARI (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Palmer Penguins (PP) | 342 | 4 | 3 | 96.78 | 89.17 | 91.58 |

## Usage

Pass a preprocessed feature matrix `X` with one sample per row and the number of clusters `c` to [OMGGLFC](OMGGLFC.m). The function loads its helpers from [Function/](Function/) automatically and selects neighborhood sizes from the data.

```matlab
[labels, U, info] = OMGGLFC(X, c);
```

| Variable | Description |
| --- | --- |
| `X` | Real, finite n-by-d matrix with n observations and d features |
| `c` | Integer number of clusters between 1 and n |
| `labels` | n-by-1 vector of cluster assignments |
| `U` | n-by-c matrix of refined fuzzy memberships with unit row sums |
| `info` | Neighborhood sizes (`K`), learned weights (`omega`), objective history (`objective`) and convergence status (`converged`) |

The optional third argument accepts any subset of the following fields. This example uses the defaults.

```matlab
opts.lambda = 10;  % Graph smoothing strength. Use 0 to skip refinement.
opts.rho = [];     % Estimate the scale weight penalty from the data.
opts.seed = 1;     % Random seed for fuzzy c-means initialization.
[labels, U, info] = OMGGLFC(X, c, opts);
```

## Dataset

[PP.mat](PP.mat) contains 342 observations from the [Palmer Penguins dataset](https://allisonhorst.github.io/palmerpenguins/) with complete measurements for all four features. The columns of `fea` are bill length (mm), bill depth (mm), flipper length (mm) and body mass (g). The demo uses the species labels in `gnd` only after clustering to evaluate and visualize the result.

## Citation

If you use OMGGL-FC in your research, please cite the current manuscript.

```bibtex
@unpublished{xu2026omgglfc,
  author = {Xu, Ruihui and Cai, Mingjie and Guo, Xiuyuan},
  title  = {Robust Clustering via Ordered Multi-Granularity Graph Learning and Fuzzy Consensus},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

---

Visit our [team homepage](https://hnu-mingjiecai.github.io/) to explore more of our publications.
