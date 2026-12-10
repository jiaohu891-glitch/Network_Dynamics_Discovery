import pandas as pd
import numpy as np
import sympy as sp
from string_create.lib import class_utils
from string_create.lib import load_utils
from string_create.lib import generate_utils
from string_create.lib import data_utils


class Creation:
    def __init__(self, cfg):
        self.type_eq = cfg.type
        self.num_eq = cfg.num
        self.fixed = cfg.fixed
        self.fixed_expr = cfg.fixed_expr
        self.config_eq = cfg.skeleton_detail
        self.config_eq_const = cfg.const_detail

        # the environment of creating skeleton
        self.env = load_utils.create_env(self.fixed, self.config_eq)
        # the list of skeletons
        self.skeleton_list = self.skeleton_create(self.fixed, self.fixed_expr, self.env, self.num_eq)
        # the const
        self.const = load_utils.const(self.fixed, self.config_eq_const)
        # the dataset of equations
        self.equation_dataset = self.equation_create(self.fixed, self.const, self.skeleton_list, cfg)

        # create dataset file
        self.file_path = 'data/%s_dataset_%s' % (self.type_eq, cfg.num * cfg.const_detail.num_of_sample)
        self.equation_dataset.to_csv(self.file_path)

    def skeleton_create(self, fixed_flag, fixed_expr, env, num_eq):

        count = 0
        skeletons = []
        if fixed_flag:
            while count < num_eq:
                fixed_eq = sp.simplify(fixed_expr)
                prefix = env.sympy_to_prefix(fixed_eq)
                infix, _ = env._prefix_to_infix(prefix, coefficients=env.coefficients, variables=env.variables)
                print(env.const)
                consts_elemns = {y: y for x in env.const for y in x}
                skeletons.append(class_utils.GenerateEquation(expr=infix, coeff_dict=consts_elemns))
                count = count + 1

        else:
            while count < num_eq:
                try:
                    prefix, variables = env.generate_equation(np.random)
                    prefix = env.add_identifier_constants(prefix)
                    consts = env.return_constants(prefix)
                    infix, _ = env._prefix_to_infix(prefix, coefficients=env.coefficients, variables=env.variables)
                    consts_elemns = {y: y for x in consts.values() for y in x}

                    skeletons.append(class_utils.GenerateEquation(expr=infix, coeff_dict=consts_elemns))
                    count = count + 1
                except TimeoutError:
                    continue
                except generate_utils.NotCorrectIndependentVariables:
                    continue
                except generate_utils.UnknownSymPyOperator:
                    continue
                except generate_utils.ValueErrorExpression:
                    continue
                except generate_utils.ImAccomulationBounds:
                    continue
                except RecursionError:
                    continue
                except KeyError:
                    continue
                except TypeError:
                    continue
                except Exception as E:
                    continue
        return skeletons

    def equation_create(self, fixed_flag, const, skeleton_list, cfg):

        if cfg.type[-1] == "F":
            idx = 0
            rows = {'equation': []}
            while idx < len(skeleton_list):
                sample_time = 0
                repeat_time = 0
                while sample_time < const.num_sample:
                    skeleton = skeleton_list[idx]
                    w_const, wout_consts = data_utils.sample_symbolic_constants(fixed_flag, skeleton, const)
                    dict_const = w_const
                    eq_string = skeleton.expr.format(**dict_const)
                    eq_string = str(sp.simplify(eq_string))
                    # if (eq_string.find("x_1") == -1) or (eq_string.find("zoo") != -1) or (eq_string.find("I") != -1) or (eq_string in rows["equation"]):
                    if (eq_string.find("zoo") != -1) or (eq_string.find("I") != -1) or (eq_string in rows["equation"]):
                        repeat_time = repeat_time + 1
                        if repeat_time == const.repeat:
                            sample_time = sample_time + 1
                            repeat_time = 0
                    else:
                        sample_time = sample_time + 1
                        rows["equation"].append(str(eq_string))
                idx = idx + 1
        else:
            idx = 0
            rows = {'equation': []}
            while idx < len(skeleton_list):
                sample_time = 0
                repeat_time = 0
                while sample_time < const.num_sample:
                    skeleton = skeleton_list[idx]
                    w_const, wout_consts = data_utils.sample_symbolic_constants(fixed_flag, skeleton, const)
                    dict_const = w_const
                    eq_string = skeleton.expr.format(**dict_const)
                    eq_string = str(sp.simplify(eq_string))
                    if (eq_string.find("x_2") == -1) or (eq_string.find("zoo") != -1) or (eq_string.find("I") != -1) or (eq_string in rows["equation"]):
                    # if (eq_string.find("zoo") != -1) or (eq_string in rows["equation"]):
                        repeat_time = repeat_time + 1
                        if repeat_time == const.repeat:
                            sample_time = sample_time + 1
                            repeat_time = 0
                    else:
                        sample_time = sample_time + 1
                        rows["equation"].append(str(eq_string))
                        print("get equations!!!!!!")
                idx = idx + 1
        return pd.DataFrame(rows)
