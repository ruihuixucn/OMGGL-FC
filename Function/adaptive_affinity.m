function [A, r] = adaptive_affinity(W, K)
%ADAPTIVE_AFFINITY  Calibrate local graphs at the neighborhood sizes K.
%   W stores Gaussian affinities by neighbor rank. A{k} stores the
%   calibrated n-by-K(k) rows in the same order, with unit row sums.
%   The column vector r gives the affinity strength at each scale.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

M = numel(K);
A = cell(M, 1);
r = zeros(M, 1);
for k = 1:M
    Wk = W(:, 1:K(k));
    mass = sum(Wk, 2);
    if any(mass == 0)
        error('OMGGLFC:AffinityZeroRow', ...
            'A Gaussian affinity row has zero mass at scale %d.', k);
    end
    Wbar = Wk ./ mass;

    % Eq. (5) uses the raw weights. Every normalized row has mean 1/K(k).
    r(k) = median(mean(Wk, 2));
    if r(k) == 0.5 || K(k) == 1
        A{k} = Wbar;
    else
        % Project each scaled row onto the probability simplex, Eq. (19).
        A{k} = project_simplex(Wbar / (2 * r(k)));
    end
end
end
