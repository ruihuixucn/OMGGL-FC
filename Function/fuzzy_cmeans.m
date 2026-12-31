function [U, info] = fuzzy_cmeans(Z, c, stream, opts)
%FUZZY_CMEANS  Fit fuzzy c-means with fuzzifier 2 and k-means++ starts.
%   Z is a row-normalized spectral embedding with n observations. Each
%   start draws its centers from the supplied random stream. The best
%   finite objective determines the n-by-c membership matrix U. info
%   records the selected start, objective, iteration count and convergence.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

best = inf;
for rep = 1:opts.fcm.replicates
    centers = initialize_centers(Z, c, stream);
    try
        [candidate, fit] = fit_once(Z, centers, opts);
    catch err
        % An empty cluster invalidates only the current start.
        if opts.fcm.replicates > 1 && strcmp(err.identifier, 'OMGGLFC:EmptyCluster')
            continue
        end
        rethrow(err)
    end
    % Keep the earliest start in case of ties.
    if isfinite(fit.objective) && fit.objective < best
        best = fit.objective;
        U = candidate;
        info = fit;
        info.best_replicate = rep;
    end
end
if ~isfinite(best)
    error('OMGGLFC:FCMFailed', 'No FCM start yielded a finite objective.');
end
end

function centers = initialize_centers(Z, c, stream)
% Sample each new center in proportion to its squared distance from
% the nearest selected center. Choose uniformly if all distances vanish.
n = size(Z, 1);
indices = zeros(1, c);
indices(1) = randi(stream, n);
selected = false(n, 1);
nearest = inf(n, 1);
for j = 2:c
    previous = indices(j - 1);
    selected(previous) = true;
    nearest = min(nearest, sum((Z - Z(previous, :)).^2, 2));
    nearest(selected) = 0;
    largest = max(nearest);
    if largest > 0
        cumulative = cumsum(nearest / largest);
        indices(j) = find(cumulative > rand(stream) * cumulative(end), 1, 'first');
    else
        remaining = find(~selected);
        indices(j) = remaining(randi(stream, numel(remaining)));
    end
end
centers = Z(indices, :);
end

function [U, info] = fit_once(Z, centers, opts)
n = size(Z, 1);
c = size(centers, 1);
D2 = zeros(n, c);
U = zeros(n, c);
previous = inf;
converged = false;
for iter = 1:opts.fcm.max_iter
    for j = 1:c
        D2(:, j) = sum((Z - centers(j, :)).^2, 2);
    end

    % Split membership evenly across coincident centers. Elsewhere,
    % fuzzifier 2 gives weights proportional to inverse squared distance.
    zero = D2 <= eps(max(1, max(D2, [], 2)));
    hasZero = any(zero, 2);
    if any(hasZero)
        matches = zero(hasZero, :);
        U(hasZero, :) = matches ./ sum(matches, 2);
    end
    if any(~hasZero)
        inverse = 1 ./ D2(~hasZero, :);
        U(~hasZero, :) = inverse ./ sum(inverse, 2);
    end

    objective = sum((U.^2) .* D2, 'all');
    if iter > 1
        scale = max(1, abs(previous));
        tol = opts.audit.abs_tol + opts.audit.rel_tol * scale;
        if objective > previous + tol
            error('OMGGLFC:FCMDescent', 'The FCM objective increased.');
        end
        if abs(objective - previous) / scale < opts.fcm.tol
            converged = true;
            break
        end
    end

    weights = sum(U.^2, 1);
    if any(weights <= eps(max(1, max(weights))))
        error('OMGGLFC:EmptyCluster', 'A fuzzy cluster has negligible weight.');
    end
    if iter < opts.fcm.max_iter
        centers = (U.^2)' * Z ./ weights';
        previous = objective;
    end
end
info.objective = objective;
info.iterations = iter;
info.converged = converged;
end
