function curv = affinity_curvature(A, K, r)
%AFFINITY_CURVATURE  Measure changes in weights on shared neighbors.
%   A{k} holds n-by-K(k) calibrated affinities with strength r(k).
%   curv.delta gives the curvature at each scale, curv.rho0 the default
%   penalty strength and curv.pi_ref the reference weights, if defined.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

M = numel(A);
n = size(A{1}, 1);
normalized = (r(:) == 0.5 | K(:) == 1);
delta = zeros(M, 1);

if M == 2
    % With a single interval, compare the two distributions directly.
    [coarse, empty] = restrict_rows(A{2}, K(1));
    local = zeros(n, 1);
    if ~all(normalized)
        local = 0.5 * sum((A{1} - coarse).^2, 2);
    end
    local(empty) = 1;
    delta(:) = mean(local);
elseif M >= 3
    for k = 2:M-1
        % Restrict all three scales to the same neighbor ranks, Eq. (7).
        width = K(k-1);
        left = restrict_rows(A{k-1}, width);
        [center, emptyCenter] = restrict_rows(A{k}, width);
        [right, emptyRight] = restrict_rows(A{k+1}, width);
        empty = emptyCenter | emptyRight;

        % Normalizing the same Gaussian weights on a shared set cancels
        % each original row sum. Set both rates to zero to avoid roundoff.
        if all(normalized(k-1:k+1))
            delta(k) = mean(empty);
            continue
        end

        % The logarithmic intervals in Eq. (8) may differ after rounding.
        vLeft = (center - left) / (log2(K(k)) - log2(K(k-1)));
        vRight = (right - center) / (log2(K(k+1)) - log2(K(k)));
        denom = 2 * (sum(vRight.^2, 2) + sum(vLeft.^2, 2));
        numer = sum((vRight - vLeft).^2, 2);

        % Eq. (9) assigns zero to two stationary rates and one to a
        % comparison where no mass remains on shared neighbors.
        local = zeros(n, 1);
        moving = denom > 0;
        local(moving) = numer(moving) ./ denom(moving);
        local(empty) = 1;
        delta(k) = mean(local);
    end
    delta(1) = delta(2);
    delta(M) = delta(M-1);
end

% For a single scale, curvature stays zero. Eqs. (10)-(11) give an
% undefined reference only when all consistency scores vanish.
delta = max(0, min(1, delta));
scores = 1 - delta;
curv.delta = delta;
curv.rho0 = 1 - mean(delta);
if curv.rho0 > 0 && sum(scores) > 0
    curv.pi_ref = scores / sum(scores);
else
    curv.pi_ref = [];
end
end

function [R, empty] = restrict_rows(A, width)
R = A(:, 1:width);
mass = sum(R, 2);
empty = (mass == 0);
R(~empty, :) = R(~empty, :) ./ mass(~empty);
R(empty, :) = 0;
end
