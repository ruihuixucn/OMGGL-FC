function tf = is_connected_knn(idx)
%IS_CONNECTED_KNN  Test connectivity of an undirected neighbor graph.
%   idx is an n-by-K matrix of neighbor indices. An edge joins i and j
%   if either observation includes the other among its K neighbors.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

[n, K] = size(idx);
rows = repmat((1:n)', K, 1);
cols = double(idx(:));
G = sparse([rows; cols], [cols; rows], true, n, n);

% A single breadth-first traversal visits every vertex iff G is connected.
seen = false(n, 1);
seen(1) = true;
queue = zeros(n, 1);
queue(1) = 1;
head = 1;
tail = 1;
while head <= tail && tail < n
    v = queue(head);
    head = head + 1;
    neighbors = find(G(:, v));
    next = neighbors(~seen(neighbors));
    if ~isempty(next)
        seen(next) = true;
        queue(tail + 1:tail + numel(next)) = next;
        tail = tail + numel(next);
    end
end
tf = (tail == n);
end
