function [labels, U, info] = demo(showPlot)
%DEMO  Run OMGGL-FC on the Palmer Penguins (PP) benchmark.
%   From the repository root, run demo or [labels, U, info] = demo().
%   The three outputs are the unmodified results of a single fit.
%   Plots appear by default in the MATLAB desktop. Use demo(false) for
%   a text-only run or demo(true) to request a figure in batch mode.
%
%   PP.mat contains the 342 observations with complete measurements of
%   bill length (mm), bill depth (mm), flipper length (mm) and body mass
%   (g), in that order. The gnd codes 1, 2 and 3 denote Adelie, Chinstrap
%   and Gentoo. Only the four measurements are used for clustering.
%
%   Data source: Palmer Station LTER, via the palmerpenguins project.
%   https://allisonhorst.github.io/palmerpenguins/
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)
%   See also OMGGLFC.

%% Load the measurements and standardize each feature
if nargin == 0
    showPlot = usejava('desktop');
end
root = fileparts(mfilename('fullpath'));
data = load(fullfile(root, 'PP.mat'), 'fea', 'gnd');
X = double(data.fea);
sd = std(X, 0, 1);
sd(sd == 0) = 1;
X = (X - mean(X, 1)) ./ sd;

%% Cluster the penguins with the paper settings
c = 3;
opts.seed = 1;
opts.rho = [];      % Estimate the penalty from cross-scale curvature.
opts.lambda = 10;   % Control smoothing on the learned graph.

timer = tic;
[predicted, U, info] = OMGGLFC(X, c, opts);
elapsed = toc(timer);
if nargout > 0
    labels = predicted;
end

%% Evaluate the partition using species labels only after fitting
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root, 'Function'));
truth = double(data.gnd(:));
counts = accumarray([predicted, truth], 1, [c, c]);
[match, correct] = hungarian_max(counts);
[nmi, ari] = partition_scores(counts);
fprintf('Palmer Penguins | %d observations, %d features, %d clusters\n', ...
    size(X, 1), size(X, 2), c);
fprintf('Seed %d | %d graph learning cycles | %.3f seconds\n', ...
    info.seed, info.iterations, elapsed);
fprintf('ACC %.2f%%   NMI %.2f%%   ARI %.2f%%\n', ...
    100 * correct / numel(truth), 100 * nmi, 100 * ari);

%% Show the fitted clusters and scale weights
% Matching changes only the display colors. The fit uses all four features.
if showPlot
    display_partition(data.fea, match(predicted), truth, info);
end
end

function [nmi, ari] = partition_scores(counts)
% Compute NMI with the arithmetic mean of entropies and the adjusted Rand
% index from the cluster-by-species contingency table.
n = sum(counts, 'all');
a = sum(counts, 2);
b = sum(counts, 1);
expected = a * b / n;
positive = counts > 0;
mi = sum((counts(positive) / n) .* log(counts(positive) ./ expected(positive)));
entropy = @(p) -sum(p(p > 0) .* log(p(p > 0)));
nmi = 2 * mi / (entropy(a / n) + entropy(b / n));

pairs = @(x) sum(x(:) .* (x(:) - 1) / 2);
chance = pairs(a) * pairs(b) / pairs(n);
ari = (pairs(counts) - chance) / ((pairs(a) + pairs(b)) / 2 - chance);
end

function display_partition(features, matched, truth, info)
colors = [0.06 0.46 0.48; 0.83 0.33 0.14; 0.34 0.32 0.69];
figure('Name', 'OMGGL-FC | Palmer Penguins', 'NumberTitle', 'off', ...
    'Color', 'w', 'Position', [100 100 1030 455]);
layout = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
title(layout, 'OMGGL-FC  |  Palmer Penguins', 'FontWeight', 'bold');

nexttile;
hold on
for j = 1:3
    rows = matched == j;
    scatter(features(rows, 1), features(rows, 2), 22, colors(j, :), ...
        'filled', 'MarkerFaceAlpha', 0.8);
end
miss = matched ~= truth;
scatter(features(miss, 1), features(miss, 2), 68, 'k', 'LineWidth', 1);
xlabel('Bill length (mm)');
ylabel('Bill depth (mm)');
title('Clusters after species matching');
legend('Adelie', 'Chinstrap', 'Gentoo', sprintf('Mismatch (%d)', nnz(miss)), ...
    'Location', 'southoutside', 'NumColumns', 2, 'Box', 'off');
grid on

nexttile;
scales = 1:numel(info.K);
plot(scales, info.pi_ref, '--o', 'Color', [0.42 0.46 0.52], 'LineWidth', 1.4);
hold on
plot(scales, info.omega, '-s', 'Color', colors(1, :), ...
    'LineWidth', 1.6, 'MarkerFaceColor', colors(1, :));
xticks(scales);
xticklabels(string(info.K));
xlim([0.75, numel(scales) + 0.25]);
xlabel('Neighborhood size K');
ylabel('Weight');
title('Scale weights');
legend('Reference', 'Learned', 'Location', 'southoutside', 'NumColumns', 2, 'Box', 'off');
grid on
end
