function [x, info] = simplex_qp(H, b, x0, opts)
%SIMPLEX_QP  Solve the scale weight subproblem in Eq. (22).
%   Minimize 0.5*x'*H*x - b'*x subject to x >= 0 and sum(x) = 1.
%   The active set starts at the previous scale weights x0. The returned
%   info describes the stopping condition and the final KKT residual.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

m = numel(b);
H = 0.5 * (H + H');
b = b(:);
tol = opts.qp.kkt_tol;
if m == 1
    x = 1;
    info = struct('iterations', 0, 'converged', true, 'kkt_residual', 0);
    return
end

x = project_simplex(x0(:));
active = x <= tol;
converged = false;
for iter = 1:opts.qp.max_iter
    free = find(~active);
    if isempty(free)
        [~, free] = max(x);
        active(free) = false;
    end

    % Solve the equality-constrained problem on the current simplex face.
    e = ones(numel(free), 1);
    KKT = [H(free, free), e; e', 0];
    rhs = [b(free); 1];
    if rcond(KKT) > 1e-12
        sol = KKT \ rhs;
    else
        sol = lsqminnorm(KKT, rhs);
    end
    candidate = zeros(m, 1);
    candidate(free) = sol(1:end-1);
    if any(candidate(free) < -tol)
        % Stop at the first coordinate that reaches the boundary.
        direction = candidate - x;
        toward = free(direction(free) < 0);
        alpha = min([1; x(toward) ./ (-direction(toward))]);
        x = x + alpha * direction;
        x(abs(x) <= tol) = 0;
        x = project_simplex(x);
        active(x <= tol) = true;
        continue
    end

    x = candidate;
    x(abs(x) <= tol) = 0;
    x = project_simplex(x);
    gradient = H * x - b;
    multipliers = gradient - mean(gradient(free));
    bad = find(active & multipliers < -tol);
    if isempty(bad)
        converged = true;
        break
    end
    % Release the most negative multiplier, breaking ties by scale order.
    [~, j] = min(multipliers(bad));
    active(bad(j)) = false;
end

gradient = H * x - b;
free = x > tol;
dual = gradient - mean(gradient(free));
info.iterations = iter;
info.converged = converged;
info.kkt_residual = max([abs(sum(x) - 1); -x; abs(dual(free)); -dual(~free)]);
end
