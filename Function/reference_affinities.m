function W = reference_affinities(knn, Kref, denom_eps)
%REFERENCE_AFFINITIES  Compute Gaussian affinities shared across scales.
%   W(i,j) is the affinity from sample i to neighbor knn.idx(i,j).
%   Kref sets the bandwidth rank and denom_eps stabilizes the denominator
%   in Eq. (3). W has the same n-by-Kmax layout as knn.dist2.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

[n, Kmax] = size(knn.idx);
sigma = sqrt(knn.dist2(:, Kref));

% Duplicate samples can give zero bandwidth. Use the first positive
% distance at or beyond Kref within the retained neighborhood.
for i = find(sigma == 0)'
    offset = find(knn.dist2(i, Kref:Kmax) > 0, 1);
    if isempty(offset)
        error('OMGGLFC:Bandwidth', ...
            'Sample %d has no positive distance among its %d neighbors.', i, Kmax);
    end
    sigma(i) = sqrt(knn.dist2(i, Kref + offset - 1));
end

neighborSigma = reshape(sigma(double(knn.idx(:))), n, Kmax);
denom = sigma .* neighborSigma + denom_eps;
W = exp(-knn.dist2 ./ denom);
end
