function knn = exact_knn(X, K, opts)
%EXACT_KNN  Find the K nearest neighbors of each row of X.
%   knn.idx and knn.dist2 are n-by-K arrays of sample indices and
%   squared Euclidean distances in increasing distance order. The query
%   block size in opts bounds the number of distance rows held at once.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

n = size(X, 1);
if K < 1 || K >= n || K ~= fix(K)
    error('OMGGLFC:NeighborCount', 'K must be an integer in [1, n-1].');
end

block = opts.knn.query_block_size;
idx = zeros(n, K, 'uint32');
dist2 = zeros(n, K);
norm2 = sum(X.^2, 2)';
for first = 1:block:n
    rows = first:min(n, first + block - 1);
    D = norm2(rows)' + norm2 - 2 * (X(rows, :) * X');
    D = max(D, 0);  % Roundoff can give slightly negative distances.
    for q = 1:numel(rows)
        i = rows(q);
        D(q, i) = Inf;
        % MINK retains sample index order for ties, as in Eq. (1).
        [d, neighbors] = mink(D(q, :), K);
        idx(i, :) = uint32(neighbors);
        dist2(i, :) = d;
    end
end
knn.idx = idx;
knn.dist2 = dist2;
end
