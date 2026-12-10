import copy
import multiprocessing
import threading

lock = threading.Lock()
import warnings

warnings.filterwarnings("ignore")

import math
import random
import time
from functools import partial
import numpy as np
import sympy as sp
import scipy.optimize as opt

import matplotlib.pyplot as plt
from tqdm import tqdm
import func_timeout
from func_timeout import func_set_timeout
import pandas as pd
import csv
import pickle

import search_2nd_phase.gp_tools as gp


import argparse

parser = argparse.ArgumentParser(description='Search_for_2ndPhase')
parser.add_argument('--case_name', help='case_name, default:"heat"', default="heat")
parser.add_argument('--dim', help='dim, default:1', default=1)
parser.add_argument('--opt_flag', help='opt_flag, default:0', default=0)
parser.add_argument('--add_str', help='add_str, default:""', default="")
parser.add_argument("--selected_csv", default=None)
parser.add_argument("--source_row", type=int, default=None)
parser.add_argument("--selected_output", default=None)
args = parser.parse_args()

# case_name = 'heat'
# case_name = 'mutu'
# case_name = 'gene'
case_name = args.case_name
dim = int(args.dim)
opt_flag = int(args.opt_flag)

add_str = args.add_str

# load data
test_data_set_path = 'data/test_data_on_%s%s.pickle' % (case_name, add_str)
with open(test_data_set_path, 'rb') as f:
    batch_data = pickle.load(f)


case_name_list = ["%s_dim=%s"%(case_name, i) for i in range(dim)]


sparse_A = np.array(batch_data['adj'].numpy(), dtype=int)
X0 = batch_data['X0'].numpy()

t_range = batch_data['t_target'].numpy()
Mask = batch_data['obs_mask'].numpy()
Y = batch_data['obs_state'].numpy()
full_time_grid = batch_data["t_target_for_test"].numpy().reshape(-1)

if len(full_time_grid) != Y.shape[0] or Y.shape != Mask.shape:
    raise ValueError(
        f"观测时间、轨迹和掩码不一致："
        f"t={len(full_time_grid)}, Y={Y.shape}, Mask={Mask.shape}"
    )
Dim = X0.shape[1]
N = X0.shape[0]

# print('*Load data OK!')

# ------------------------------------
#            setting up
# ------------------------------------

min_ = 1
max_ = 5

tol_err = 5e-3   # for mutu # for heat, gene

timeout_second = 10.0*60

# This value is related to the maximum complexity of the equation to be optimized,
# and the larger the value, the higher the complexity of the equation to be optimized.
num_choose = multiprocessing.cpu_count()

# distribution of constants
min_const = -3.0
max_const = 3.0
sampling_const = partial(random.uniform, min_const, max_const)


# ------------------------------------
# build psets of f and g based on dim
# ------------------------------------
def build_psets(dim=1):
    # ---------- f -----------------
    pset_f = gp.PrimitiveSet("F", dim, prefix='x')
    pset_f.addPrimitive(lambda x, y: np.nan_to_num(np.add(x, y), nan=1e30),
                        2, name='Add')
    pset_f.addPrimitive(lambda x, y: np.nan_to_num(np.subtract(x, y), nan=1e30),
                        2, name='Sub')
    pset_f.addPrimitive(lambda x, y: np.nan_to_num(np.multiply(x, y), nan=1e30),
                        2, name='Mul')
    pset_f.addPrimitive(lambda x, y: np.nan_to_num(np.divide(x, y), nan=1e30),
                        2, name='Div')
    pset_f.addPrimitive(lambda x: np.nan_to_num(np.exp(x), nan=1e30),
                        1, name='exp')
    pset_f.addPrimitive(lambda x: np.nan_to_num(np.sin(x), nan=1e30),
                        1, name='sin')
    pset_f.addPrimitive(lambda x: np.nan_to_num(np.cos(x), nan=1e30),
                        1, name='cos')
    # pset.addPrimitive(lambda x, y: np.nan_to_num(np.power(x, y)),
    #                   2, name='Pow')
    # pset.addPrimitive(lambda x, y: np.nan_to_num(np.add(x, y)),
    #                   2, name='add')
    # pset.addPrimitive(lambda x, y: np.nan_to_num(np.subtract(x, y)),
    #                   2, name='sub')
    # pset.addPrimitive(lambda x, y: np.nan_to_num(np.multiply(x, y)),
    #                   2, name='mul')
    # pset.addPrimitive(lambda x, y: np.nan_to_num(np.divide(x, y)),
    #                   2, name='div')
    pset_f.addPrimitive(lambda x, y: np.nan_to_num(np.power(np.abs(x), np.abs(y))),
                       2, name='Pow')
    pset_f.addEphemeralConstant('C',
                                sampling_const)

    # ---------- g -----------------
    pset_g = gp.PrimitiveSet("G", int(dim * 2), prefix='x')

    pset_g.addPrimitive(lambda x, y: np.nan_to_num(np.add(x, y), nan=1e30),
                        2, name='Add')
    pset_g.addPrimitive(lambda x, y: np.nan_to_num(np.subtract(x, y), nan=1e30),
                        2, name='Sub')
    pset_g.addPrimitive(lambda x, y: np.nan_to_num(np.multiply(x, y), nan=1e30),
                        2, name='Mul')
    pset_g.addPrimitive(lambda x, y: np.nan_to_num(np.divide(x, y), nan=1e30),
                        2, name='Div')
    pset_g.addPrimitive(lambda x: np.nan_to_num(np.exp(x), nan=1e30),
                        1, name='exp')
    pset_g.addPrimitive(lambda x: np.nan_to_num(np.sin(x), nan=1e30),
                        1, name='sin')
    pset_g.addPrimitive(lambda x: np.nan_to_num(np.cos(x), nan=1e30),
                        1, name='cos')
    pset_g.addPrimitive(lambda x, y: np.nan_to_num(np.power(np.abs(x), np.abs(y))),
                       2, name='Pow')
    pset_g.addEphemeralConstant('C',
                                sampling_const)

    pset = (pset_f, pset_g)

    return pset_f, pset_g, pset


pset_f, pset_g, pset = build_psets(Dim)

converter = {
    'Sub': lambda x, y: x - y,
    'Div': lambda x, y: x / y,
    'Mul': lambda x, y: x * y,
    'Add': lambda x, y: x + y,
    'Neg': lambda x: -x,
    'Pow': lambda x, y: x ** y,
    'Inv': lambda x: x ** (-1),
    'Sqrt': lambda x: sp.sqrt(x),
    'exp': lambda x: sp.exp(x),
    'sin': lambda x: sp.sin(x),
    'cos': lambda x: sp.cos(x),
}


# used to save the complexity of searched equations

def stat_complex(pop):
    Stat_Complex = {}
    for p_i in pop:
        complex_of_eq = len(p_i[0][0]) + len(p_i[0][1])
        if complex_of_eq not in Stat_Complex.keys():
            Stat_Complex[complex_of_eq] = 1
        else:
            Stat_Complex[complex_of_eq] += 1
    return Stat_Complex


def eval_func(ind_i_1_2, pset, X0, sparse_A, Y, Mask, Stat_Complex=None):
    # print('.')
    pset_f_, pset_g_ = pset

    # print(str(ind_i))
    eval_func_f = gp.compile(ind_i_1_2[0], pset_f_)
    eval_func_g = gp.compile(ind_i_1_2[1], pset_g_)

    with gp.stdout_redirected():  # Ignoring warning errors encountered in solving initial value problems
        # lock.acquire()
        soluation_Y, t_range = gp.solve_ivp(eval_func_f, eval_func_g, X0, sparse_A, t_eval=full_time_grid)
        # lock.release()

    # loss = np.mean(np.abs(soluation_Y[Mask == 1] - Y[Mask == 1]))
    #loss = np.sqrt(np.mean((soluation_Y[Mask == 1] - Y[Mask == 1])**2)/np.mean(Y[Mask == 1]**2))
    loss = np.mean(np.abs(soluation_Y[Mask == 1] - Y[Mask == 1]))/np.mean(np.abs(Y[Mask == 1]))

    # print(eval_func_(x))
    # loss = np.mean(np.abs(eval_func_f(*[x[:, i].reshape(-1, 1) for i in range(x.shape[1])]) - y))
    if Stat_Complex is not None:
        complex_of_eq = len(ind_i_1_2[0]) + len(ind_i_1_2[1])
        loss = loss * np.exp(float(Stat_Complex[complex_of_eq] / np.sum(list(Stat_Complex.values()))))
    return np.nan_to_num(loss, nan=1e30)


@func_set_timeout(timeout_second)
def optimize_in_scipy(on_core_i, fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol, callback, options):
    # if on_core_i == 1:
    #     time.sleep(5)
    res = opt.minimize(fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol, callback, options)
    return res


def optimize_in_scipy_with_timeout_check(on_core_i, fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol,
                                         callback, options):
    lock.acquire()  # opt.minimize is not thread-safety, so we add lock here
    try:
        res = optimize_in_scipy(on_core_i, fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol, callback,
                                options)
        print('*ok! on core [%s]' % on_core_i, end='\n')
    except func_timeout.exceptions.FunctionTimedOut:
        print('Warning: optimize_in_scipy time out! on core [%s]' % on_core_i, end='\n')
        res = None
    lock.release()
    return res


def multistart(on_core_i, fun, x0, nrestart=1, full_output=False, args=(), method=None, jac=None, hess=None, hessp=None,
               bounds=None, constraints=(), tol=None, callback=None, options=None):
    res_list = np.empty(nrestart, dtype=object)
    res = optimize_in_scipy_with_timeout_check(on_core_i, fun, x0, args, method, jac, hess, hessp, bounds, constraints,
                                               tol, callback, options)
    # print(res)
    res_list[0] = res
    for i in range(nrestart - 1):
        new_x0 = x0 + np.array([random.gauss(0, 1) * 1. for _ in range(x0.shape[0])])
        res = optimize_in_scipy_with_timeout_check(on_core_i, fun, new_x0, args, method, jac, hess, hessp, bounds,
                                                   constraints, tol, callback, options)
        res_list[i + 1] = res
        # print(res)

    res_fun_list = []
    for res in res_list:
        if res is None:
            res_fun_list.append(1e30)
        else:
            res_fun_list.append(res.fun)
    sort_res_list = res_list[np.argsort(res_fun_list)]
    if full_output:
        return sort_res_list[0], sort_res_list
    else:
        return sort_res_list[0]


# Define our evaluation function
def optimizeConstants(individual, X0, sparse_A, Y, Mask, on_core_i, opt_const_dim=-1):
    # s_time = time.time()
    # Optimize the constants
    constants_f = np.array(list(map(lambda n: n.value,
                                    filter(lambda n: isinstance(n, gp.Terminal) and not isinstance(n.value, str),
                                           individual[0]))))
    if opt_const_dim > 0:
        constants_f = constants_f[:opt_const_dim]
    num_constants_f = len(constants_f)
    constants_g = np.array(list(map(lambda n: n.value,
                                    filter(lambda n: isinstance(n, gp.Terminal) and not isinstance(n.value, str),
                                           individual[1]))))
    if opt_const_dim > 0:
        constants_g = constants_g[:opt_const_dim]
    num_constants_g = len(constants_g)
    constants = np.concatenate([constants_f, constants_g], axis=-1)

    if constants.size > 0:
        def setConstants(individual, constants):
            optIndividual = individual
            c = 0
            for i in range(0, len(optIndividual)):
                if isinstance(optIndividual[i], gp.Terminal) and not isinstance(optIndividual[i].value, str) and c < len(constants):
                    optIndividual[i].value = np.nan_to_num(constants[c])
                    optIndividual[i].name = str(optIndividual[i].value)
                    c += 1
            return optIndividual

        def evaluate(constants, individual):
            # individual = setConstants(individual, constants)
            individual_f_ = setConstants(individual[0], constants[:num_constants_f])
            individual_g_ = setConstants(individual[1], constants[num_constants_f:])
            return eval_func((individual_f_, individual_g_), pset, X0, sparse_A, Y, Mask)

        def evaluateLM(constants):
            return evaluate(constants, individual)

        # res = multistart(evaluateLM, constants, nrestart=1, method='BFGS', options={'maxiter': 8})
        # res = multistart(on_core_i, evaluateLM, constants, nrestart=1, method='BFGS', options={'maxiter': 8})
        res = multistart(on_core_i, evaluateLM, constants, nrestart=1, method='BFGS')
        # res = multistart(on_core_i, evaluateLM, constants, nrestart=1, method='L-BFGS-B', options={'maxiter': 8})
        # res = multistart(on_core_i, evaluateLM, constants, nrestart=1, method='L-BFGS-B')
        # res = multistart(on_core_i, evaluateLM, constants, nrestart=1, method='BFGS')
        # res = multistart(evaluateLM, constants, nrestart=2, method='BFGS', options={'maxiter': 8})
        # res = multistart(evaluateLM, constants, nrestart=2, method='BFGS')
        # print(res)
        # print(time.time()-s_t)
        if res is not None:
            individual_f = setConstants(individual[0], res.x[:num_constants_f])
            individual_g = setConstants(individual[1], res.x[num_constants_f:])
        else:
            individual_f = setConstants(individual[0], np.array([sampling_const() for _ in range(num_constants_f)]))
            individual_g = setConstants(individual[1], np.array([sampling_const() for _ in range(num_constants_g)]))
        # print('opt constant\'s cost = %.2fs' % (time.time() - s_t), res.fun)

        return (individual_f, individual_g)
    else:
        return individual


def tournamentSelection(P, num=12, prob=0.9):
    Q = random.sample(P, num)
    while len(Q) > 1:
        sort_index = np.argsort([ii[1] for ii in Q])
        E = Q[sort_index[0]]
        if random.uniform(0, 1) < prob:
            break
        Q.remove(E)
    return E


def eval_pop(pop):
    pop_eval = []
    for idx in tqdm(range(len(pop))):
        ind_i_1 = pop[idx][0][0]
        ind_i_2 = pop[idx][0][1]
        ind_i_fitness = eval_func((ind_i_1, ind_i_2), pset, X0, sparse_A, Y, Mask)
        pop_eval.append([(ind_i_1, ind_i_2), ind_i_fitness])
    return pop_eval


def multi_processing_eval_pop(pop, num_running_each_core=10):
    store_all = []
    store_all2 = []
    with multiprocessing.Pool() as p:
        for i in range(math.ceil(len(pop) / num_running_each_core)):
            pop_eval = p.apply_async(eval_pop, args=(
                pop[i * num_running_each_core:i * num_running_each_core + num_running_each_core],))
            store_all.append(pop_eval)
        p.close()
        p.join()
        # for i in tqdm(store_all):
        for i in store_all:
            store_all2.append(i.get())

    new_pop = []
    for store_i in store_all2:
        new_pop += store_i
    # print(len(new_pop))

    return new_pop


def evolve(pop, num_evo):
    pop_new = []
    for _ in range(num_evo):
        ind_one = tournamentSelection(pop, num=12)
        ind_one_new = gp.Mutations_f_g(ind_one[0], pset, sampling_const, converter, min_=min_, max_=max_)
        # ind_one_old, ind_one_fit_old = pop.pop(0)
        pop_new.append([ind_one_new, 1e30])
    return pop_new


def choose(pop, num_choose):
    Stat_Complex = stat_complex(pop)
    fitness_list = []
    for p_i in pop:
        complex_of_eq = len(p_i[0][0]) + len(p_i[0][1])
        fitness_list.append(p_i[1] * np.exp(float(Stat_Complex[complex_of_eq] / np.sum(list(Stat_Complex.values())))))
    pop_choose = np.array(pop)[np.argsort(fitness_list)[:num_choose]].tolist()
    print([len(p_i[0][0])+len(p_i[0][1]) for p_i in pop_choose])
    return pop_choose

def choose_best(pop, num_choose):
    if num_choose == -1:
        pop_choose = np.array(pop)[np.argsort([p_i[1] for p_i in pop])].tolist()
    else:
        pop_choose = np.array(pop)[np.argsort([p_i[1] for p_i in pop])[:num_choose]].tolist()
    # print([len(p_i[0][0])+len(p_i[0][1]) for p_i in pop_choose])
    return pop_choose

def choose_diversity(pop, num_choose):
    pop_choose = get_return_pop(pop, filter=False)
    if num_choose is None:
        return pop_choose
    return pop_choose[:num_choose]


# multi processing
def opt_constant_one_core(pop, core_i, opt_const_dim=-1):
    pop_opt = []
    for i in tqdm(range(len(pop))):
        # print(' on core [%s] : %s/%s ... ' % (core_i, i + 1, len(pop)))
        ind_i = copy.deepcopy(pop[i][0])
        ind_i = optimizeConstants(ind_i, X0, sparse_A, Y, Mask, core_i, opt_const_dim=opt_const_dim)
        ind_i_fitness = eval_func(ind_i, pset, X0, sparse_A, Y, Mask)
        pop_opt.append([ind_i, ind_i_fitness])
    return pop_opt


def multi_processing_opt_constant(pop, num_running_each_core=10, opt_const_dim=-1):
    store_all = []
    store_all2 = []
    with multiprocessing.Pool() as p:
        # num_each = pop_size
        for i in range(math.ceil(len(pop) / num_running_each_core)):
            pop_opt = p.apply_async(opt_constant_one_core, args=(
                pop[i * num_running_each_core:i * num_running_each_core + num_running_each_core], i + 1, opt_const_dim, ))
            store_all.append(pop_opt)
        p.close()
        p.join()
        # for i in tqdm(store_all):
        for i in store_all:
            store_all2.append(i.get())

    new_pop = []
    for store_i in store_all2:
        new_pop += store_i
    print(len(new_pop))

    return new_pop


def get_return_pop(pop, filter=True):
    # compute complex for each one in pop
    complex_of_eq_list = []
    for idx in range(len(pop)):
        complex_of_eq = len(pop[idx][0][0]) + len(pop[idx][0][1])
        pop[idx].append(complex_of_eq)
        complex_of_eq_list.append(complex_of_eq)
    #
    complex_of_eq_list_sort = sorted(list(set(complex_of_eq_list)))
    best_ind_list = []
    for complex_i in complex_of_eq_list_sort:
        best_ind_complex_i = None
        for p_i in pop:
            if p_i[-1] == complex_i:
                if best_ind_complex_i is None or p_i[1] < best_ind_complex_i[1]:
                    best_ind_complex_i = p_i
        best_ind_list.append(best_ind_complex_i)

    #filter bad inds
    if filter:
        best_ind_list_filter = []
        for ind in best_ind_list:
            if ind[1] <= tol_err:
                best_ind_list_filter.append(ind)
    else:
        best_ind_list_filter = best_ind_list

    return best_ind_list_filter

def optimize_selected_equation():
    if args.source_row is None or args.selected_output is None:
        parser.error("--selected_csv 需要同时指定 --source_row 和 --selected_output")
    if dim != 1 or Dim != 1:
        parser.error("此入口只处理一维测试系统")

    selected = pd.read_csv(args.selected_csv, dtype={"f_eq": str, "g_eq": str})
    rows = selected.loc[selected["source_row"].astype(int) == args.source_row]
    if len(rows) != 1:
        raise ValueError(f"source_row={args.source_row} 应恰好对应一条已选方程")

    row = rows.iloc[0]
    original = (
        gp.PrimitiveTree.from_string_sympy(row["f_eq"], pset_f),
        gp.PrimitiveTree.from_string_sympy(row["g_eq"], pset_g),
    )

    # 用同一份轨迹、初值和掩码重新计算优化前的误差。
    loss_before = float(eval_func(original, pset, X0, sparse_A, Y, Mask))

    start = time.perf_counter()
    proposed = optimizeConstants(
        copy.deepcopy(original), X0, sparse_A, Y, Mask,
        on_core_i=0, opt_const_dim=-1,
    )
    elapsed = time.perf_counter() - start

    loss_proposed = float(eval_func(proposed, pset, X0, sparse_A, Y, Mask))
    accepted = np.isfinite(loss_proposed) and loss_proposed < loss_before

    result = row.to_dict()
    result.update({
        "source_row": args.source_row,
        "f_eq_before": row["f_eq"],
        "g_eq_before": row["g_eq"],
        "f_eq": gp.TreeToDeadStr(proposed[0], converter) if accepted else row["f_eq"],
        "g_eq": gp.TreeToDeadStr(proposed[1], converter) if accepted else row["g_eq"],
        "fitness_before": loss_before,
        "fitness_after": loss_proposed if accepted else loss_before,
        "constopt_accepted": bool(accepted),
        "constopt_seconds": elapsed,
    })
    pd.DataFrame([result]).to_csv(args.selected_output, index=False)



def main(case_name):
    seed = 666
    random.seed(seed)
    np.random.seed(seed)

    s_time = time.time()
    
    POP_saved_to_draw = []
    
    print('\r\n*init pop from file ...')
    # # init from file
    POP = []
    init_pop_str = pd.read_csv('search_2nd_phase/eq_str_%s%s.csv' % (case_name, add_str), header=None, names=['f_eq_str', 'g_eq_str'])

    for ii in tqdm(range(len(init_pop_str))):
        f_eq_str = init_pop_str.iloc[ii]['f_eq_str']
        g_eq_str = init_pop_str.iloc[ii]['g_eq_str']
        b1 = gp.PrimitiveTree.from_string_sympy(f_eq_str, pset_f)
        b2 = gp.PrimitiveTree.from_string_sympy(g_eq_str, pset_g)
        POP.append([(b1, b2), 1e30])
    
    

    # # linear scale
    # print('\r\n*linear scale ...')
    # for ii in tqdm(range(len(init_pop_str))):
    #     f_eq_str = init_pop_str.iloc[ii]['f_eq_str']
    #     g_eq_str = init_pop_str.iloc[ii]['g_eq_str']
    #     linear_a, linear_b = random.uniform(min_const, max_const), random.uniform(min_const, max_const)
    #     f_eq_str_scaled = "%.4f + %.4f * (%s)"%(linear_a, linear_b, f_eq_str)
    #     b1 = gp.PrimitiveTree.from_string_sympy(f_eq_str_scaled, pset_f)
    #     linear_a, linear_b = random.uniform(min_const, max_const), random.uniform(min_const, max_const)
    #     g_eq_str_scaled = "%.4f + %.4f * (%s)"%(linear_a, linear_b, g_eq_str)
    #     b2 = gp.PrimitiveTree.from_string_sympy(g_eq_str_scaled, pset_g)
    #     POP.append([(b1, b2), 1e30])
    #
    # print('\r\n* opt linear scale ...')
    # opt
    # multi processing
    # s_opt_time = time.time()
    # multi_processing
    if opt_flag == 1:
        POP = multi_processing_opt_constant(list(reversed(POP)),
                                                     num_running_each_core=max(1,
                                                                               len(POP) // multiprocessing.cpu_count()), opt_const_dim=-1)
    # pop_opt = eval_pop(pop_opt)
    
    # print("-opt cost = %.2fs" % (time.time() - s_opt_time))

    # eval
    # print('\r\n* eval linear scale ...')
    # POP = multi_processing_eval_pop(POP, num_running_each_core=max(1, len(POP) // multiprocessing.cpu_count()))
    
    # eval
    # POP = eval_pop(POP)
    print('\r\n* eval init pop ...')
    POP = multi_processing_eval_pop(POP, num_running_each_core=max(1, len(POP) // multiprocessing.cpu_count()))
    # best_ind = POP[np.argsort([s_i[1] for s_i in POP])[0]]
    # ii = -1
    # print('**[ %s ] mean :' % (ii + 1), np.mean([s_i[1] for s_i in POP]), 'best :', best_ind[1], ' | ',
    #       str(sp.simplify(
    #           gp.TreeToDeadStr(best_ind[0][0], converter))), ' | ', str(sp.simplify(
    #         gp.TreeToDeadStr(best_ind[0][1], converter))),
    #       "time cost = %.2fs" % (time.time() - s_time))
    
    init_pop_size = len(POP)
    
    best_ind = POP[np.argsort([s_i[1] for s_i in POP])[0]]
    ii = -1
    print('**[ %s ] mean :' % (ii + 1), np.mean([s_i[1] for s_i in POP]), 'best :', best_ind[1], ' | ',
          str(sp.simplify(
              gp.TreeToDeadStr(best_ind[0][0], converter))), ' | ', str(sp.simplify(
            gp.TreeToDeadStr(best_ind[0][1], converter))),
          "time cost = %.2fs" % (time.time() - s_time))

    best_list = get_return_pop(POP, filter=False)
    
    best_list.sort(key=lambda candidate: candidate[1])
    
    
    rows = {'case_name': [], 'f_eq':[], 'g_eq':[], 'fitness':[], 'complex':[]}
    
    for best_i in best_list[:10]:
        rows['case_name'].append(case_name)
        rows['f_eq'].append(str(sp.simplify(gp.TreeToDeadStr(best_i[0][0], converter))))
        rows['g_eq'].append(str(sp.simplify(gp.TreeToDeadStr(best_i[0][1], converter))))
        rows['fitness'].append(str(best_i[1]))
        rows['complex'].append(str(best_i[-1]))
    pd.DataFrame(rows).to_csv('pretrain_knowledge_eq_%s_dim%s_optflag%s_addstr%s.csv'%(args.case_name, args.dim, args.opt_flag, args.add_str))
    
if __name__ == "__main__":
    if args.selected_csv is not None:
        optimize_selected_equation()
    else:
        for case_name in case_name_list:
            main(case_name)
# if __name__ == "__main__":
#     for case_name in case_name_list:
#         main(case_name)
