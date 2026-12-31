function S = edge_values_to_sparse(idx, values)
%EDGE_VALUES_TO_SPARSE  Expand neighbor weights into a sparse graph.
%   idx and values are n-by-K arrays in the same neighbor order.
%   Entry (i,j) in values supplies the edge from i to idx(i,j).
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

[n, K] = size(idx);
if ~isequal(size(values), [n, K])
    error('OMGGLFC:EdgeShape', 'Indices and weights must have the same size.');
end
rows = repmat((1:n)', K, 1);
S = sparse(rows, double(idx(:)), values(:), n, n);
end
