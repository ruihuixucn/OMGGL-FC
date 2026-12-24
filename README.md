# OMGGL-FC

Official MATLAB implementation of **Robust Clustering via Ordered Multi-Granularity Graph Learning and Fuzzy Consensus**.

Ruihui Xu, Mingjie Cai, and Chaoqun Huang  
Manuscript in preparation for submission to *Knowledge-Based Systems* (KBS).

OMGGL-FC tracks how the relative weights of shared neighbors change as neighborhoods grow. It uses cross-scale affinity curvature to learn a global graph and a weight for each scale. It then combines the weighted local fuzzy partitions with the global partition and refines the consensus on the learned graph.

## Usage

To cluster the Iris dataset into three groups, run the following commands in MATLAB from the repository root.

```matlab
addpath('function');
load fisheriris
rng(0);
labels = OMGGL_FC(meas.', 3, 6);
```

`OMGGL_FC` expects one sample per column. The example transposes `meas`, uses 6 nearest neighbors per sample, and assigns each of the 150 samples to one of 3 clusters.


## Citation

If you use OMGGL-FC in your research, please cite the current manuscript.

```bibtex
@unpublished{xu2026omgglfc,
  author = {Xu, Ruihui and Cai, Mingjie and Huang, Chaoqun},
  title  = {Robust Clustering via Ordered Multi-Granularity Graph Learning and Fuzzy Consensus},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

---

Visit our [team homepage](https://hnu-mingjiecai.github.io/) to explore more of our publications.
