function X = project_simplex(Y)
%PROJECT_SIMPLEX  Project vectors onto the probability simplex.
%   Each row is projected independently. A column vector represents a
%   single set of scale weights and keeps its original orientation.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

asColumn = iscolumn(Y);
if asColumn
    Y = Y';
end
[n, k] = size(Y);
X = zeros(n, k);
for i = 1:n
    % The positive coordinates share a threshold chosen for unit mass.
    v = Y(i, :);
    sorted = sort(v, 'descend');
    excess = cumsum(sorted) - 1;
    count = find(sorted - excess ./ (1:k) > 0, 1, 'last');
    if isempty(count)
        X(i, :) = ones(1, k) / k;
    else
        X(i, :) = max(v - excess(count) / count, 0);
    end
end
if asColumn
    X = X';
end
end
