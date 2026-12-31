function [assignment, bestScore] = hungarian_max(score)
%HUNGARIAN_MAX  Find a maximum-weight assignment for a square score matrix.
%   assignment(i) gives the column matched to row i. bestScore is the sum
%   of the selected scores. The Hungarian algorithm takes O(c^3) time for
%   a c-by-c matrix.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

[c, cols] = size(score);
if ~ismatrix(score) || c ~= cols || any(~isfinite(score(:)))
    error('OMGGLFC:HungarianInput', 'Expected a finite square score matrix.');
end
cost = max(score(:)) - score;

% Column 1 is a dummy starting point. Actual column j has index j+1.
u = zeros(c, 1);
v = zeros(c + 1, 1);
matchedRow = zeros(c + 1, 1);
parent = zeros(c + 1, 1);
for i = 1:c
    matchedRow(1) = i;
    current = 1;
    slack = inf(c + 1, 1);
    used = false(c + 1, 1);

    % Extend the shortest augmenting path until it reaches a free column.
    while matchedRow(current) ~= 0
        used(current) = true;
        row = matchedRow(current);
        delta = inf;
        next = 0;
        for j = 2:c+1
            if used(j)
                continue
            end
            reduced = cost(row, j - 1) - u(row) - v(j);
            if reduced < slack(j) || (reduced == slack(j) && current < parent(j))
                slack(j) = reduced;
                parent(j) = current;
            end
            if slack(j) < delta
                delta = slack(j);
                next = j;
            end
        end
        for j = 1:c+1
            if used(j)
                u(matchedRow(j)) = u(matchedRow(j)) + delta;
                v(j) = v(j) - delta;
            else
                slack(j) = slack(j) - delta;
            end
        end
        current = next;
    end

    % Reverse the matches along this path to add one new pair.
    while current ~= 1
        previous = parent(current);
        matchedRow(current) = matchedRow(previous);
        current = previous;
    end
end

assignment = zeros(c, 1);
assignment(matchedRow(2:end)) = (1:c)';
bestScore = sum(score(sub2ind([c, c], (1:c)', assignment)));
end
