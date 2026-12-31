function gradient = spectral_gradient(idx, F, L, degree, block)
%SPECTRAL_GRADIENT  Differentiate the trace of F' * L * F on graph edges.
%   idx lists neighbors by rank, F is the n-by-c embedding, L is the
%   symmetric normalized Laplacian, and degree contains the n vertex
%   degrees. The gradient has the same n-by-K layout as idx.
%   block limits the number of observations processed at once.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

% Each directed edge affects the degrees at both endpoints. The terms
% h(i) and h(j) account for their effect on the normalized Laplacian.
Z = F ./ sqrt(degree);
h = sum(F .* (F - L * F), 2) ./ degree;
[n, K] = size(idx);
gradient = zeros(n, K);
for first = 1:block:n
    rows = first:min(n, first + block - 1);
    for rank = 1:K
        neighbors = idx(rows, rank);
        gradient(rows, rank) = 0.5 * (h(rows) + h(neighbors)) ...
            - sum(Z(rows, :) .* Z(neighbors, :), 2);
    end
end
end
