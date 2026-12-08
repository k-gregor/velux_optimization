import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import pandas as pd



# TODO: indifference thresholds, no "lower is better", add assertions
def normalize(gc_data):
    row_min = gc_data.min(axis=1)
    row_range = gc_data.max(axis=1) - row_min
    result = gc_data.sub(row_min, axis=0).div(row_range, axis=0)
    return result.fillna(0)

# sensitivity analysis with this normalization, not per RCP.
# iland_one_gc_normalized = (iland_one_gc - iland_one_gc.min()) / (iland_one_gc.max() - iland_one_gc.min())

def convert_to_optimizer_input(gc_data, location_names, scenario_variable_name):
    df_long = gc_data.stack().rename("value")
    df_long.index.set_names(location_names + [scenario_variable_name, "management", "ES"], inplace=True)
    df_long = df_long.reorder_levels(["ES"] + location_names + [scenario_variable_name, "management"])
    df_long = df_long.unstack('ES')
    df_long.columns.name = None # removes an arbitrarily added "management" column, the managements are their own columns now.
    return df_long


TOLERANCE = 0.00001


def prepare_for_optimization(gc_data, location_names, scenario_name):
    normalized_gc_data = gc_data.groupby(scenario_name, group_keys=False).apply(normalize)

    return convert_to_optimizer_input(normalized_gc_data, location_names=location_names, scenario_variable_name=scenario_name)


class InfeasibleConstraintsError(Exception):
    pass


def es_min_constraint_rows(es_vals, es, n_scenarios, es_min_constraints):
    """Optional lower bounds on the (normalized) score of single ecosystem services, enforced in every climate
    scenario. Rows of es_vals are ordered ES-major, scenario-minor. Returns None if no bound is active."""
    rows, rhs = [], []
    for i, e in enumerate(es):
        if es_min_constraints and es_min_constraints.get(e, 0) > 0:
            for j in range(n_scenarios):
                rows.append(es_vals[i * n_scenarios + j])
                rhs.append(es_min_constraints[e])
    return {'lhs': np.array(rows), 'rhs': rhs} if rows else None


def build_global_lp(es_vals, es, rcps, es_weights, global_constraints, es_min_constraints=None):
    """
    One sparse LP over all grid cells. Each cell keeps its own block of variables [z, w_1..w_k]; the blocks are only
    coupled by one row per global constraint and climate scenario:
    sum over cells and managements of coefficient * w  >= (or <=)  bound.
    The objective is the sum of all z, so without an active global constraint every cell gets its independent optimum.

    :param es_vals: normalized values of dimension (#cells, #es * #scenarios, #managements), ES-major, scenario-minor
    :param global_constraints: list of (coefficients, sense, bound) with sense '>=' or '<='.
                               coefficients has dimension (#cells, #scenarios, #managements): contribution to the
                               regional total if the whole cell is given to that management, e.g. area * raw harvest
    :return: dict of keyword arguments for linprog
    """
    n_cells, _, n_man = es_vals.shape
    n_col = n_man + 1  # z plus the managements

    objs, ineq_blocks, rhs_ineqs, eq_blocks, rhs_eqs, bounds = [], [], [], [], [], []
    for c in range(n_cells):
        obj, lhs_ineq, rhs_ineq, lhs_eq, rhs_eq, bound = get_optimization_inputs_for_gridcell_general_min_max_distance(
            es_vals[c], rcps, es_weights,
            additional_constraints=es_min_constraint_rows(es_vals[c], es, len(rcps), es_min_constraints))
        objs.append(obj)
        ineq_blocks.append(sparse.coo_matrix(lhs_ineq))
        rhs_ineqs.append(rhs_ineq)
        eq_blocks.append(sparse.coo_matrix(np.array(lhs_eq)))
        rhs_eqs.append(rhs_eq)
        bounds.extend(bound)

    # the coupling rows in the form "<= rhs" (">=" is multiplied by -1)
    coupling_blocks, coupling_rhs = [], []
    for coefficients, sense, bound in global_constraints:
        assert sense in ('>=', '<='), "unknown constraint type " + str(sense)
        sign = -1 if sense == '>=' else 1
        # totals can be of the order 1e11, so every row is rescaled to keep the matrix well conditioned
        scale = abs(bound) or np.abs(coefficients).max(axis=2).sum(axis=0).max() or 1.0
        block = np.zeros((len(rcps), n_cells, n_col))
        block[:, :, 1:] = sign * np.transpose(coefficients, (1, 0, 2)) / scale
        coupling_blocks.append(sparse.csr_matrix(block.reshape(len(rcps), n_cells * n_col)))
        coupling_rhs.append(np.full(len(rcps), sign * bound / scale))

    return dict(
        c=np.concatenate(objs),
        A_ub=sparse.vstack([sparse.block_diag(ineq_blocks)] + coupling_blocks, format="csc"),
        b_ub=np.concatenate(rhs_ineqs + coupling_rhs),
        A_eq=sparse.block_diag(eq_blocks, format="csc"),
        b_eq=np.concatenate(rhs_eqs),
        bounds=bounds,
    )


def optimize_all_gridcells(es_vals, es, rcps, es_weights, global_constraints, es_min_constraints=None):
    """Solves the LP of build_global_lp. Returns the portfolios with dimension (#cells, #managements)."""
    lp = build_global_lp(es_vals, es, rcps, es_weights, global_constraints, es_min_constraints)
    result = linprog(method="highs-ipm", **lp)
    if result.status == 2:
        raise InfeasibleConstraintsError("the constraints cannot be satisfied for the region as a whole")
    assert result.success, "Global optimization failed: " + result.message

    portfolios = result.x.reshape(es_vals.shape[0], es_vals.shape[2] + 1)[:, 1:].copy()
    portfolios[np.abs(portfolios) < TOLERANCE] = 0.0
    assert np.all(np.abs(portfolios.sum(axis=1) - 1) < TOLERANCE), "Not all portfolios sum to 1"
    assert np.all(portfolios >= 0), "negative portfolio values"
    return portfolios


def optimize_gridcell(gc_data_for_optimizer, location, location_names, management_options, climate_scenarios, es, scenario_columnname, es_columnname, es_weights=None, es_min_constraints=None):
    gc_data_for_optimizer = gc_data_for_optimizer[gc_data_for_optimizer[scenario_columnname].isin(climate_scenarios)]

    gc_data_for_optimizer[scenario_columnname] = pd.Categorical(
        gc_data_for_optimizer[scenario_columnname],
        categories=climate_scenarios,
        ordered=True
    )
    gc_data_for_optimizer[es_columnname] = pd.Categorical(
        gc_data_for_optimizer[es_columnname],
        categories=es,
        ordered=True
    )
    gc_data_for_optimizer = gc_data_for_optimizer.sort_values(
        by=location_names + [es_columnname, scenario_columnname]
    )

    n_climate_scenarios = len(climate_scenarios)
    if n_climate_scenarios > 1:
        # Data needs to be grouped by ES first, because the weights will later be put like [0.2, 0.2, 0.2, 0.1, 0.1, 0.1, ...]
        assert np.all(gc_data_for_optimizer.iloc[0:n_climate_scenarios][es_columnname] == es[0]), "Order of the optimization data is broken!"

    raw_optimizer_data = gc_data_for_optimizer.loc[:, management_options].to_numpy()

    additional_constraints = es_min_constraint_rows(raw_optimizer_data, es, n_climate_scenarios, es_min_constraints)

    opt_result = solve_optimization_for_gridcell_general_min_max_distance(raw_optimizer_data, rcps=climate_scenarios, es_weights=es_weights, additional_constraints=additional_constraints)

    if not opt_result.success and additional_constraints is not None:
        raise InfeasibleConstraintsError("Constraints cannot be satisfied for gc " + str(location))
    assert opt_result.success == True, "Optimization failed for gc " + str(location)

    portfolio = opt_result.x[1:]
    portfolio[np.abs(portfolio) < TOLERANCE] = 0.0

    portfolio_sum = np.sum(portfolio)
    assert np.abs(portfolio_sum - 1) < TOLERANCE, "Optimization result does not sum to 1 but " + str(portfolio_sum) + " for gc " + str(location)
    assert np.all(portfolio >= 0), "negative portfolio values"

    return pd.Series({management_options[i]: portfolio[i] for i in range(len(management_options))})

def compute_mean_portfolios(grp):
    hexagon_mean_portfolio = grp.mean(axis=0)
    portfolio_sum = hexagon_mean_portfolio.values.sum()
    assert np.abs(portfolio_sum-1) < TOLERANCE, "Averaged portfolio does not sum to 1 but to " + str(portfolio_sum) + " for hexagon " + str(grp.index.get_level_values('Germany_id')[0])
    return hexagon_mean_portfolio



def solve_optimization_for_gridcell_general_min_max_distance(es_vals, rcps, es_weights=None, m_upper_bounds=None, m_lower_bounds=None, additional_constraints=None, lambda_opt=0, infeasible_management_idxs=[]):
    obj, lhs_ineq, rhs_ineq, lhs_eq, rhs_eq, bounds = get_optimization_inputs_for_gridcell_general_min_max_distance(es_vals, rcps, es_weights, m_upper_bounds, m_lower_bounds, additional_constraints, lambda_opt, infeasible_management_idxs)

    return linprog(c=obj, A_ub=lhs_ineq, b_ub=rhs_ineq,
                   A_eq=lhs_eq, b_eq=rhs_eq, bounds=bounds,
                   method="revised simplex")

# converts all the ES values etc into the proper mathematical values, arrays, etc., to be then plugged into the solver
def get_optimization_inputs_for_gridcell_general_min_max_distance(es_vals, rcps, es_weights=None, m_upper_bounds=None, m_lower_bounds=None, additional_constraints=None, lambda_opt=0, infeasible_management_idxs=[]):

    """
    This assumes that the es_vals are already normalized.
    In order to be able to use weights, it is easier to optimize the maximal distance to the optimum instead of minimizing the worst case.
    The result is the same, but including the weights is mathematically more convenient.
    :param es_vals: the value matrix of dimension (#es, #strategies)
    :param rcps: just used to double check the size of es_vals
    :param es_weights: should be a list of doubles with dimension (1, #es) to give a weighting for each ecosystem indicator.
                        the weightings do not need to sum up to 1 as by construction, the es_vals are bound to [0, 1] so the weighting does not need to be normalized, the result will be the same.
    :param m_upper_bounds: upper bounds for the distribution of management strategies. Here can be specified how large a fraction of the gridcell may maximally be given to one strategy.
    :param m_lower_bounds: lower bounds for the management strategies.
    :param additional_constraints: dictionary with LHS and RHS of additional constraints in the form LHS >= RHS, e.g. lower bound for c sequestration
    :return: solution of the linear program, including meta information. Get the distribution via solution.x[1:] (the first value of x is a value of a proxy variable)
    """

    n_vals = np.squeeze((es_vals.shape[0],)) / len(rcps)

    # e.g: z, omega_base, omega_toBd, omega_toNe, omega_toFree, omega_toFreeB
    obj = np.zeros(es_vals.shape[1] + 1)
    obj[0] = 1

    dists = np.ones_like(es_vals) - es_vals

    # with a control parameter lambda to get a solution between balanced and average (see diaz-balteiro 2018)
    # see methods section of optimization paper.

    if es_weights is None:
        es_weights = np.ones_like(es_vals) / es_vals.shape[0]
    else:
        n_weights = np.squeeze(np.shape(es_weights))
        assert n_weights == n_vals, "not the right dimension of weights: " + str(n_weights) + " weights but variables: " + str(n_vals)

        if len(rcps) > 1:
            # [0.5, 0.2, 0.3] --> [0.5, 0.5, 0.2, 0.2, 0.3, 0.3]
            es_weights = np.repeat(es_weights, len(rcps))

        es_weights = np.transpose(np.tile(np.array(es_weights), (es_vals.shape[1], 1)))

    if lambda_opt > 0:
        obj[0] = 1-lambda_opt
        obj[1:] = np.dot(np.transpose(es_weights[:, 0]), dists) * lambda_opt/dists.shape[0]

    # one inequality per indicator with -1 for the z and k values for the k strategies
    # e.g. sum_s omega_s dist(es, s) - z <= 0
    lhs_ineq = np.ones((es_vals.shape[0], es_vals.shape[1] + 1)) * (-1)
    lhs_ineq[:, 1:] = es_weights * dists
    rhs_ineq = np.zeros_like(es_weights[:, 0])

    rows_all_zero, = np.where(np.count_nonzero(es_vals, axis=1) == 0)  # 1 because the z variable will always have coefficient 1
    if len(rows_all_zero) > 0:
        print('Warning: ' + str(len(rows_all_zero)) + ' rows where found where an indicator for an RCP had all zeros for each strategy.')

    if additional_constraints is not None:
        # additional inequalities
        assert additional_constraints['lhs'].shape[0] == len(additional_constraints['rhs']) or\
               (len(additional_constraints['lhs'].shape) == 1 and len(additional_constraints['rhs']) == 1), "shape mismatch, lhs=" + str(additional_constraints['lhs']) + " vs rhs=" + str(additional_constraints['rhs'])

        # one 0 for the z, k values for the k strategies. In the other dimension, one line per rcp.
        lhs_ineq_add = np.zeros((len(additional_constraints['rhs']), es_vals.shape[1] + 1))
        lhs_ineq_add[:, 1:] = np.array(additional_constraints['lhs']) * (-1)
        rhs_ineq_add = np.array(additional_constraints['rhs']) * (-1)
        lhs_ineq = np.concatenate((lhs_ineq, lhs_ineq_add))
        rhs_ineq = np.concatenate((rhs_ineq, rhs_ineq_add))

    # one equality for the sum of management fractions to be 1
    lhs_eq = [list(np.ones(es_vals.shape[1] + 1))]
    lhs_eq[0][0] = 0
    rhs_eq = [1]

    # one equality for every infeasible management w_man = 0
    for inf_man in infeasible_management_idxs:
        print('Warning, management ' + str(inf_man) + ' is infeasible!')
        lhs_eq_inf = [0 for i in range(es_vals.shape[1] + 1)]
        lhs_eq_inf[inf_man+1] = 1  # first column is the z value, so need to add 1!
        lhs_eq.append(lhs_eq_inf)
        rhs_eq.append(0)

    if m_upper_bounds is None:
        m_upper_bounds = np.ones(es_vals.shape[1])
    else:
        assert m_upper_bounds.shape == (es_vals.shape[1],)
    if m_lower_bounds is None:
        m_lower_bounds = np.zeros(es_vals.shape[1])
    else:
        assert m_lower_bounds.shape == (es_vals.shape[1],)

    assert np.all(m_lower_bounds < m_upper_bounds), "The provided lower bounds were not all smaller than the provided upper bounds. This is an infeasible problem."

    # first bound is for the proxy variable z
    bounds = [(0, float("inf"))] + [(m_lower_bounds[x], m_upper_bounds[x]) for x in range(es_vals.shape[1])]

    return obj, lhs_ineq, rhs_ineq, lhs_eq, rhs_eq, bounds