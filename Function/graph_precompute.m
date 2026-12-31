function pre = graph_precompute(A, K, curv)
%GRAPH_PRECOMPUTE  Compute the fixed terms of the graph learning problem.
%   A{k} stores the n-by-K(k) affinities in nearest-neighbor order.
%   curv contains the scale curvatures, default strength and reference
%   weights. pre stores the Gram matrix, normalization factor, initial
%   weights and constant offset used in the stopping criterion.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

% Only shared neighbors contribute to each Frobenius inner product.
M = numel(A);
GA = zeros(M, M);
for k = 1:M
    for ell = k:M
        r = min(K(k), K(ell));
        value = sum(A{k}(:, 1:r) .* A{ell}(:, 1:r), 'all');
        GA(k, ell) = value;
        GA(ell, k) = value;
    end
end

% The mean squared graph norm qA in Eq. (12) is independent of omega.
qA = mean(diag(GA));
if ~isfinite(qA) || qA <= 0
    error('OMGGLFC:GraphNormalization', ...
        'The mean squared affinity norm must be finite and positive.');
end

if isempty(curv.pi_ref)
    omega0 = ones(M, 1) / M;
else
    omega0 = curv.pi_ref(:);
end

pre.GA = GA;
pre.qA = qA;
pre.delta = curv.delta(:);
pre.rho0 = curv.rho0;
pre.omega0 = omega0;

% Evaluate the offset C0 in Eq. (25) at the initial weights. This equals
% 2/M - rho0 * ||pi||^2 when pi exists and 2/M otherwise.
pre.offset = pre.rho0 * sum(omega0.^2) + (2 / M) * pre.delta' * omega0;
end
