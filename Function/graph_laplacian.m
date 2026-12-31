function [L, degree] = graph_laplacian(idx, values)
%GRAPH_LAPLACIAN  Construct the symmetric normalized Laplacian in Eq. (13).
%   idx and values store the n-by-K directed neighbor indices and weights.
%   L is sparse. The n-by-1 vector degree refers to the symmetrized graph.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

n = size(idx, 1);
S = edge_values_to_sparse(idx, values);
B = 0.5 * (S + S');
degree = full(sum(B, 2));

% A zero diagonal for isolated observations keeps their rows in L zero.
active = degree > 0;
invRoot = zeros(n, 1);
invRoot(active) = 1 ./ sqrt(degree(active));
R = spdiags(invRoot, 0, n, n);
normalized = R * B * R;
L = spdiags(double(active), 0, n, n) - 0.5 * (normalized + normalized');
end
