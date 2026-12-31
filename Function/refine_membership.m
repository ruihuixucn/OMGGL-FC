function [U, info] = refine_membership(C, L, opts)
%REFINE_MEMBERSHIP  Smooth the n-by-c consensus C on the learned graph.
%   Eq. (17) minimizes ||U-C||_F^2 + lambda*trace(U'*L*U) over matrices
%   with nonnegative rows summing to one. L is the symmetric normalized
%   Laplacian. info reports the objective and projected gradient residual.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

lambda = opts.lambda;
U = C;
LU = L * U;
initial = lambda * sum(U .* LU, 'all');
objective = initial;

% The eigenvalues of L are in [0, 2]. For half the objective, the
% gradient U-C+lambda*L*U therefore has Lipschitz constant 1+2*lambda.
curvature = 1 + 2 * lambda;
step = 1 / curvature;
momentum = (sqrt(curvature) - 1) / (sqrt(curvature) + 1);
G = lambda * LU;
Uold = U;
Gold = G;
iterations = 0;
restarts = 0;
residual = max(abs(U - project_rows(U - G)), [], 'all');

while residual > opts.refine.tol && iterations < opts.refine.max_iter
    % The gradient is affine, so extrapolating it saves a sparse product.
    Y = U + momentum * (U - Uold);
    GY = G + momentum * (G - Gold);
    candidate = project_rows(Y - step * GY);
    Lcandidate = L * candidate;
    value = sum((candidate - C).^2, 'all') + lambda * sum(candidate .* Lcandidate, 'all');

    % Restart without momentum if the accelerated step increases the objective.
    if value > objective + 32 * eps(max(1, abs(objective)))
        restarts = restarts + 1;
        candidate = project_rows(U - step * G);
        Lcandidate = L * candidate;
        value = sum((candidate - C).^2, 'all') + lambda * sum(candidate .* Lcandidate, 'all');
    end
    if value > objective + opts.audit.abs_tol + opts.audit.rel_tol * max(1, abs(objective))
        error('OMGGLFC:RefinementDescent', 'The refinement objective increased.');
    end

    Uold = U;
    Gold = G;
    U = candidate;
    objective = value;
    G = U - C + lambda * Lcandidate;
    residual = max(abs(U - project_rows(U - G)), [], 'all');
    iterations = iterations + 1;
end

% The projected residual tests stationarity under the simplex constraints.
rowError = max(abs(sum(U, 2) - 1));
negativity = max(0, -min(U(:)));
if ~isfinite(residual) || residual > opts.refine.tol || ...
        rowError > opts.audit.simplex_tol || negativity > opts.audit.simplex_tol || ...
        ~isfinite(objective) || ...
        objective > initial + opts.audit.abs_tol + opts.audit.rel_tol * max(1, abs(initial))
    error('OMGGLFC:RefinementFailed', ...
        'Refinement failed after %d iterations (projected residual %.3g).', iterations, residual);
end
info.iterations = iterations;
info.restarts = restarts;
info.objective = objective;
info.kkt_residual = residual;
info.converged = residual <= opts.refine.tol;
end

function U = project_rows(Y)
% Each row has a separate simplex threshold, including the c = 1 case.
[n, c] = size(Y);
ordered = sort(Y, 2, 'descend');
thresholds = (cumsum(ordered, 2) - 1) ./ (1:c);
count = sum(ordered > thresholds, 2);
threshold = thresholds((1:n)' + n * (count - 1));
U = max(Y - threshold, 0);
end
