function model = global_graph_learning(A, idx, K, curv, c, opts)
%GLOBAL_GRAPH_LEARNING  Learn scale weights, a global graph and its embedding.
%   A{k} stores n-by-K(k) affinities for the first K(k) neighbors in idx.
%   curv provides the reference weights and default penalty strength.
%   c is the number of clusters. opts controls the penalty and solvers.
%
%   model contains the weights omega, normalized Laplacian L, n-by-c
%   embedding F, penalty strength rho and convergence information.
%   model.objective starts at initialization and records J_log after
%   each block coordinate descent cycle.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

pre = graph_precompute(A, K, curv);
pre.rho = pre.rho0;
if ~isempty(opts.rho)
    pre.rho = opts.rho;
end
if pre.rho > 0 && isempty(curv.pi_ref)
    error('OMGGLFC:UndefinedReference', ...
        'The reference weights are undefined. Set opts.rho to zero or [].');
end

% The weighted local graphs give a feasible starting point for Eq. (14).
idx = idx(:, 1:max(K));
omega = pre.omega0;
S = fuse_graphs(A, omega, size(idx, 2));
[L, degree] = graph_laplacian(idx, S);
F = spectral_embedding(L, c, opts, degree);
[Snorm2, b] = graph_products(S, A);
objective = zeros(opts.bcd.max_iter + 1, 1);
objective(1) = graph_objective(Snorm2, b, omega, pre, F, L, c);

bcdConverged = false;
qpConverged = true;
for t = 1:opts.bcd.max_iter
    % Eq. (22) updates scale weights on the probability simplex.
    [H, cq] = weight_problem(pre, b);
    [omega, qpInfo] = simplex_qp(H, cq, omega, opts);
    qpConverged = qpConverged && qpInfo.converged;
    afterWeights = graph_objective(Snorm2, b, omega, pre, F, L, c);

    % Eq. (23) updates the graph on the fixed neighborhood support.
    fused = fuse_graphs(A, omega, size(idx, 2));
    [S, L, degree] = update_graph(S, fused, idx, F, L, degree, ...
        pre.qA, c, opts.bcd.row_block_size);
    [Snorm2, b] = graph_products(S, A);
    afterGraph = graph_objective(Snorm2, b, omega, pre, F, L, c);

    % Eq. (24) uses the bottom c eigenvectors. Retry with a larger
    % eigensolver budget if numerical error breaks descent.
    F = spectral_embedding(L, c, opts, degree);
    value = graph_objective(Snorm2, b, omega, pre, F, L, c);
    tol = opts.audit.abs_tol + opts.audit.rel_tol * max(1, abs(afterGraph));
    if value > afterGraph + tol
        retry = opts;
        retry.eigs.force_rescue = true;
        F = spectral_embedding(L, c, retry, degree);
        value = graph_objective(Snorm2, b, omega, pre, F, L, c);
    end
    check_descent([objective(t), afterWeights, afterGraph, value], opts);
    objective(t + 1) = value;

    % Keep the fixed offset in the denominator of Eq. (25).
    change = abs(value - objective(t)) / max(1, abs(objective(t)));
    if change < opts.bcd.tol
        bcdConverged = true;
        break
    end
end

model.omega = omega;
model.F = F;
model.L = L;
model.rho = pre.rho;
model.objective = objective(1:t + 1);
model.iterations = t;
model.bcd_converged = bcdConverged;
model.qp_converged = qpConverged;
model.converged = bcdConverged && qpConverged;
end

function [H, cq] = weight_problem(pre, b)
M = numel(b);
if pre.rho == pre.rho0
    % Subtracting a common constant from cq leaves the simplex minimizer
    % unchanged and allows the default update to use delta directly.
    H = pre.GA + pre.qA * pre.rho0 * eye(M);
    cq = b - (pre.qA / M) * pre.delta;
else
    % Positive rescaling keeps the quadratic program well scaled for
    % user-specified penalties, including values much larger than one.
    scale = max(1, pre.rho);
    strength = pre.rho / scale;
    H = pre.GA / pre.qA / scale + strength * eye(M);
    cq = b / pre.qA / scale + strength * pre.omega0;
end
end

function fused = fuse_graphs(A, omega, Kmax)
% Zero padding is implicit because all scales share the neighbor order.
fused = zeros(size(A{1}, 1), Kmax);
for k = 1:numel(A)
    cols = 1:size(A{k}, 2);
    fused(:, cols) = fused(:, cols) + omega(k) * A{k};
end
end

function [Snorm2, b] = graph_products(S, A)
Snorm2 = sum(S.^2, 'all');
b = zeros(numel(A), 1);
for k = 1:numel(A)
    b(k) = sum(S(:, 1:size(A{k}, 2)) .* A{k}, 'all');
end
end

function [S, L, degree] = update_graph(S, fused, idx, F, L, degree, qA, c, block)
if size(S, 2) == 1
    return  % A single candidate per row fixes its weight at one.
end
G = spectral_gradient(idx, F, L, degree, block) / c;
target = project_simplex(fused - (qA / 2) * G);
direction = target - S;
movement = sum(direction.^2, 'all');
if movement == 0
    return
end

% Armijo backtracking evaluates the change in reconstruction analytically.
% The normalized Laplacian must be rebuilt at each trial step.
linear = sum((S - fused) .* direction, 'all') * (2 / qA);
slope = linear + sum(G .* direction, 'all');
oldSpectral = trace(F' * (L * F)) / c;
step = 1;
for trial = 1:50
    candidate = (1 - step) * S + step * target;
    [newL, newDegree] = graph_laplacian(idx, candidate);
    deltaRecon = step * (linear + step * movement / qA);
    newSpectral = trace(F' * (newL * F)) / c;
    roundoff = 16 * eps(max([1, abs(oldSpectral), abs(newSpectral), abs(deltaRecon)]));
    if deltaRecon + newSpectral - oldSpectral <= 1e-4 * step * slope + roundoff
        S = candidate;
        L = newL;
        degree = newDegree;
        return
    end
    step = step / 2;
end
error('OMGGLFC:GraphLineSearch', 'No feasible descent step was found for the graph.');
end

function check_descent(values, opts)
names = {'omega', 'S', 'F'};
for k = 2:numel(values)
    tol = opts.audit.abs_tol + opts.audit.rel_tol * max(1, abs(values(k - 1)));
    if ~isfinite(values(k)) || values(k) > values(k - 1) + tol
        error('OMGGLFC:GraphDescent', ...
            'The %s update failed the Stage II descent check.', names{k - 1});
    end
end
end
