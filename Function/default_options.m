function opts = default_options(user)
%DEFAULT_OPTIONS  Validate optional inputs and set the paper defaults.
%   A scalar structure can override lambda, rho and seed. The remaining
%   fields specify the numerical settings shared by the three stages.
%
%   Author: Ruihui Xu (ruihuixu@hnu.edu.cn)

opts.lambda = 10;
opts.rho = [];
opts.seed = 1;
if nargin > 0 && ~isequal(user, [])
    validateattributes(user, {'struct'}, {'scalar'}, 'OMGGLFC', 'opts');
    fields = fieldnames(user);
    for j = 1:numel(fields)
        name = fields{j};
        if ~ismember(name, {'lambda', 'rho', 'seed'})
            error('OMGGLFC:UnknownOption', ...
                'Unknown option "%s". Supported fields are lambda, rho and seed.', name);
        end
        value = user.(name);
        if strcmp(name, 'rho') && isequal(value, [])
            continue
        end
        if strcmp(name, 'seed')
            attributes = {'real', 'finite', 'scalar', 'nonnegative', 'integer', '<=', 2^32 - 1};
        else
            attributes = {'real', 'finite', 'scalar', 'nonnegative'};
        end
        validateattributes(value, {'numeric'}, attributes, 'OMGGLFC', ['opts.' name]);
        opts.(name) = full(double(value));
    end
end

% Limit the working memory of distance and gradient calculations.
opts.knn.query_block_size = 512;
opts.bcd.row_block_size = 4096;
opts.numeric.denom_eps = 1e-12;

% Stage II uses block coordinate descent and a simplex-constrained QP.
opts.bcd.tol = 1e-6;
opts.bcd.max_iter = 100;
opts.qp.kkt_tol = 1e-10;
opts.qp.max_iter = 1000;
opts.eigs.tol = 1e-8;
opts.eigs.max_iter = 500;
opts.eigs.rescue_max_iter = 1000;
opts.eigs.force_rescue = false;

% Each embedding has its own set of FCM starts for a given seed.
opts.fcm.replicates = 20;
opts.fcm.tol = 1e-6;
opts.fcm.max_iter = 200;
opts.refine.tol = 1e-8;
opts.refine.max_iter = 2000;

opts.audit.abs_tol = 1e-10;
opts.audit.rel_tol = 1e-8;
opts.audit.simplex_tol = 1e-6;
end
