function F = spectral_embedding(L, c, opts, degree)
%SPECTRAL_EMBEDDING  Compute the bottom c eigenvectors of a graph Laplacian.
%   For the symmetric normalized Laplacian L, degree is the degree vector
%   before normalization. The n-by-c output F has orthonormal columns
%   as required by Eq. (24). Row normalization occurs only before FCM.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

n = size(L, 1);
want = min(n, c + 1);
if want == n || n <= 20
    [V, eigenvalues] = eig(full(L), 'vector');
    [~, order] = sort(real(eigenvalues), 'ascend');
    F = real(V(:, order(1:c)));
else
    % Include each connected component explicitly. An iterative solver
    % alone can miss directions in a repeated zero eigenspace.
    basis = component_basis(L, degree);
    if size(basis, 2) >= want
        F = full(basis(:, 1:c));
    else
        V = complete_basis(L, full(basis), want, opts.eigs);
        F = V(:, 1:c);
    end
end

% Resolve sign ambiguity using the largest entry in absolute value.
for j = 1:c
    [~, i] = max(abs(F(:, j)));
    if F(i, j) < 0
        F(:, j) = -F(:, j);
    end
end
end

function V = complete_basis(L, V, want, settings)
% Shift the spectrum so the smallest eigenvalues of L become the largest.
n = size(L, 1);
dmax = max(full(diag(L)));
alpha = 2 * dmax;
T = alpha * speye(n) - L;
request = min(n - 1, want + size(V, 2));
eo.tol = settings.tol;
eo.v0 = 1 + sin((1:n)' * sqrt(2));
eo.v0 = eo.v0 / norm(eo.v0);
if ~settings.force_rescue
    eo.maxit = settings.max_iter;
    eo.p = min(n, max(20, 2 * request + 5));
    [vectors, D, flag] = eigs(T, request, 'largestreal', eo);
end
if settings.force_rescue || flag ~= 0
    eo.maxit = settings.rescue_max_iter;
    eo.p = min(n, max(40, 4 * request + 10));
    [vectors, D, flag] = eigs(T, request, 'largestreal', eo);
end
if flag ~= 0
    error('OMGGLFC:Eigensolver', 'The Laplacian eigensolver did not converge.');
end

% Orthogonalize positive modes against the known nullspace and each other.
[eigenvalues, order] = sort(alpha - real(diag(D)), 'ascend');
vectors = real(vectors(:, order));
for j = 1:numel(eigenvalues)
    if eigenvalues(j) <= 1e-10 * max(1, dmax)
        continue
    end
    v = vectors(:, j) - V * (V' * vectors(:, j));
    lengthV = norm(v);
    if lengthV > 1e-10
        V(:, end+1) = v / lengthV; %#ok<AGROW>
    end
    if size(V, 2) >= want
        return
    end
end
error('OMGGLFC:Eigensolver', 'Too few independent Laplacian eigenvectors were found.');
end

function basis = component_basis(L, degree)
% Number the components by their first observation, including isolates.
n = size(L, 1);
adjacency = spones(L - spdiags(diag(L), 0, n, n)).';
component = zeros(n, 1);
count = 0;
queue = zeros(n, 1);
for first = 1:n
    if component(first) ~= 0
        continue
    end
    count = count + 1;
    head = 1;
    tail = 1;
    queue(1) = first;
    component(first) = count;
    while head <= tail
        neighbors = find(adjacency(:, queue(head)));
        head = head + 1;
        next = neighbors(component(neighbors) == 0);
        component(next) = count;
        queue(tail + 1:tail + numel(next)) = next;
        tail = tail + numel(next);
    end
end

% Each component contributes a vector proportional to sqrt(degree).
% Keep it sparse until the number of required columns is known.
weights = sqrt(degree);
weights(degree == 0) = 1;
basis = sparse((1:n)', component, weights, n, count);
lengths = sqrt(sum(basis.^2, 1));
basis = basis * spdiags(1 ./ lengths(:), 0, count, count);
end
