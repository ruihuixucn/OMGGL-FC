function [knn, scale] = build_knn_ladder(X, opts)
%BUILD_KNN_LADDER  Construct nested neighborhoods for the rows of X.
%   knn stores the neighbor indices and squared distances up to the
%   largest retained scale. scale.K_list gives the retained sizes in
%   increasing order. opts controls the block size for neighbor searches.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

n = size(X, 1);
Kref = min(n - 1, max(2, ceil(log(n))));

% Eq. (2) starts at half the reference size, rounded up. Keep each size once.
exponents = -1:ceil(log2((n - 1) / Kref));
candidates = unique(min(n - 1, ceil(Kref * 2.^exponents)));
if n > 2
    candidates = candidates(candidates >= 2);
end

% Expand the search until it covers the first connected scale at or
% above Kref and the next coarser scale, when one exists.
width = min(n - 1, max(32, 2 * Kref));
knn = exact_knn(X, width, opts);
refIndex = find(candidates == Kref, 1);
for j = refIndex:numel(candidates)
    last = min(j + 1, numel(candidates));
    if candidates(last) > width
        width = min(n - 1, 2 * width);
        knn = exact_knn(X, width, opts);
    end
    if is_connected_knn(knn.idx(:, 1:candidates(j)))
        break
    elseif j == numel(candidates)
        error('OMGGLFC:Connectivity', 'The complete neighbor graph is disconnected.');
    end
end

K = candidates(1:last);
knn.idx = knn.idx(:, 1:K(end));
knn.dist2 = knn.dist2(:, 1:K(end));

scale.K_ref = Kref;
scale.K_conn = candidates(j);
scale.K_list = K;
end
