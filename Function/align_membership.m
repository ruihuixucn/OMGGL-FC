function [Ualigned, score] = align_membership(Ulocal, Uglobal)
%ALIGN_MEMBERSHIP  Match local clusters to global clusters by fuzzy overlap.
%   Both inputs are n-by-c membership matrices. The optimal permutation
%   in Eq. (15) maps each local column to a global column. Ualigned is
%   the reordered local partition and score is the total matched overlap.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

overlap = Ulocal' * Uglobal;
[perm, score] = hungarian_max(overlap);
Ualigned = zeros(size(Ulocal));
Ualigned(:, perm) = Ulocal;
end
