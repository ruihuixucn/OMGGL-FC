function [labels, U, info] = OMGGLFC(X, c, opts)
%OMGGLFC  Ordered multi-granularity graph learning and fuzzy consensus.
%   [labels, U] = OMGGLFC(X, c) clusters the n rows of a preprocessed
%   n-by-d feature matrix X into c clusters. X must be real and finite.
%   Scale the features before calling this function. See demo for the
%   column standardization used with tabular data.
%
%   [labels, U, info] = OMGGLFC(X, c, opts) accepts a scalar structure
%   with any of the following optional fields.
%       lambda   Nonnegative graph smoothing strength (default 10).
%                Zero returns the consensus without refinement.
%       rho      Nonnegative scale weight penalty (default []). An empty
%                value selects rho0 = 1 - mean(delta) from the data.
%       seed     Integer in [0, 2^32-1] for FCM starts (default 1).
%
%   Outputs
%       labels   n-by-1 cluster indices in 1:c.
%       U        n-by-c refined memberships. Each row sums to one.
%       info     K, r, delta, pi_ref and omega describe the local scales.
%                rho0 and rho give the default and applied penalties.
%                objective records Stage II from initialization through
%                the last iteration. C is the consensus before refinement.
%                converged summarizes the graph and fuzzy solvers.
%
%   Example
%       data = load('PP.mat', 'fea');
%       X = (data.fea - mean(data.fea, 1)) ./ std(data.fea, 0, 1);
%       [labels, U, info] = OMGGLFC(X, 3);
%
%   Reference
%       Robust Clustering via Ordered Multi-Granularity Graph Learning
%       and Fuzzy Consensus (OMGGL-FC), Algorithm 1.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)
%   See also demo.

%% Initialization
narginchk(2, 3);
if nargin < 3
    opts = struct();
end
validateattributes(X, {'numeric', 'logical'}, {'2d', 'nonempty', 'real', 'finite'}, ...
    mfilename, 'X', 1);
if size(X, 1) < 2
    error('OMGGLFC:SampleCount', 'X must contain at least two observations.');
end
validateattributes(c, {'numeric'}, {'real', 'scalar', 'integer', 'positive', ...
    '<=', size(X, 1)}, mfilename, 'c', 2);
X = double(X);
c = double(c);

% Make the helpers available only for the duration of this call.
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(fileparts(mfilename('fullpath')), 'Function'));
opts = default_options(opts);

%% Stage I. Ordered neighborhoods and adaptive affinity calibration
[knn, scale] = build_knn_ladder(X, opts);
K = scale.K_list;
W = reference_affinities(knn, scale.K_ref, opts.numeric.denom_eps);
idx = knn.idx;
clear knn
[A, r] = adaptive_affinity(W, K);
clear W

%% Stage II. Curvature-guided global graph learning
curv = affinity_curvature(A, K, r);
model = global_graph_learning(A, idx, K, curv, c, opts);

%% Stage III. Fuzzy consensus and membership refinement
[U, C, stats] = fuzzy_consensus(A, idx, K, model.omega, model.F, model.L, c, opts);
[~, labels] = max(U, [], 2);

%% Output
info.K = K;
info.K_ref = scale.K_ref;
info.K_conn = scale.K_conn;
info.r = r;
info.delta = curv.delta;
info.pi_ref = curv.pi_ref;
info.omega = model.omega;
info.rho0 = curv.rho0;
info.rho = model.rho;
info.lambda = opts.lambda;
info.seed = opts.seed;
info.objective = model.objective;
info.iterations = model.iterations;
info.bcd_converged = model.bcd_converged;
info.qp_converged = model.qp_converged;
info.C = C;
info.consensus = stats;
info.converged = model.converged && stats.converged;
if ~info.converged
    warning('OMGGLFC:IterationLimit', ...
        'An iteration limit was reached. Inspect the solver flags in info.');
end
end
