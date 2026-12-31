function [U, C, stats] = fuzzy_consensus(A, idx, K, omega, F, L, c, opts)
%FUZZY_CONSENSUS  Align, combine and refine the fuzzy partitions in Stage III.
%   A{k} stores the weights of the first K(k) neighbors in each row of
%   idx. The learned weights omega combine the aligned local partitions.
%   F and L are the global embedding and normalized Laplacian from Stage II.
%   C and U are n-by-c memberships before and after graph refinement.
%   stats records the FCM fits, alignment scores and refinement diagnostics.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

% Reserve the first substream for the global partition. Each local fit
% then starts independently of how many random draws earlier fits used.
stream = RandStream('mrg32k3a', 'Seed', double(opts.seed));
[Ug, globalFit] = fuzzy_cmeans(normalize_rows(F), c, stream, opts);

M = numel(K);
localSum = zeros(size(F, 1), c);
localFits = cell(M, 1);
scores = zeros(M, 1);
converged = globalFit.converged;
for k = 1:M
    [Lk, degree] = graph_laplacian(idx(:, 1:K(k)), A{k});
    Fk = spectral_embedding(Lk, c, opts, degree);
    stream.Substream = k + 1;
    [Uk, localFits{k}] = fuzzy_cmeans(normalize_rows(Fk), c, stream, opts);
    [Uk, scores(k)] = align_membership(Uk, Ug);
    localSum = localSum + omega(k) * Uk;
    converged = converged && localFits{k}.converged;
end

% Eq. (16) gives the global partition the mean weight of one local scale.
C = (M * localSum + Ug) / (M + 1);
[U, refinement] = refine_membership(C, L, opts);

stats.global_fcm = globalFit;
stats.local_fcm = localFits;
stats.alignment_scores = scores;
stats.refinement = refinement;
stats.converged = converged && refinement.converged;
end

function F = normalize_rows(F)
% A truncated zero eigenspace can omit entire connected components.
% Leave their rows at zero to avoid magnifying roundoff.
lengths = vecnorm(F, 2, 2);
cutoff = 32 * eps(max(1, max(lengths))) * sqrt(size(F, 2));
active = lengths > cutoff;
F(active, :) = F(active, :) ./ lengths(active);
F(~active, :) = 0;
end
