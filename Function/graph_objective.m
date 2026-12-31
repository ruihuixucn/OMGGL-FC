function value = graph_objective(Snorm2, b, omega, pre, F, L, c)
%GRAPH_OBJECTIVE  Evaluate the recorded Stage II objective J_log.
%   Snorm2 is the squared Frobenius norm of S. Each b(k) is the inner
%   product of S and A{k}. pre contains fixed graph and penalty terms.
%   F is the n-by-c embedding of the normalized graph Laplacian L.
%   The scalar output includes the fixed offset used in Eq. (25).
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

% Expand the reconstruction term in Eq. (14) without forming A_omega.
recon = Snorm2 - 2 * omega' * b + omega' * pre.GA * omega;
tol = 1e-10 + 1e-8 * max(1, abs(Snorm2));
if recon < -tol
    error('OMGGLFC:NegativeReconstruction', ...
        'Squared graph reconstruction error is negative beyond roundoff.');
end
recon = max(recon, 0) / pre.qA;
spectral = trace(F' * (L * F)) / c;

if pre.rho == pre.rho0
    % The identity rho0 * pi = (1 - delta) / M and sum(omega) = 1
    % absorb C0 into the expanded penalty at the default strength.
    quadratic = pre.rho0 * sum(omega.^2);
    linear = (2 / numel(omega)) * pre.delta' * omega;
    value = recon + quadratic + linear + spectral;
else
    % The centered form avoids cancellation for large penalty strengths.
    penalty = pre.rho * sum((omega - pre.omega0).^2);
    value = recon + penalty + pre.offset + spectral;
end
end
