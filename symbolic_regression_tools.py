#!/usr/bin/env python
# -*- coding: utf-8 -*-

# import os
# import pickle

import time

# import pysr; pysr.install()
# pysr.julia_helpers.init_julia()
#
import pysr
import torch

pysr.julia_helpers.init_julia()
from pysr import PySRRegressor
from gplearn.genetic import SymbolicRegressor
import sympy as sp

# from transformer_sr.NSR_fast import FastNSR


def perform_symbolic_regression(X_train, Y_train, SRtype='pysr'):
    if SRtype == 'gplearn':
        function_set = ['add',
                        'sub',
                        'mul',
                        'div',
                        'sqrt',
                        'log',
                        # 'abs',
                        'neg',
                        'inv',
                        ]
        converter = {
            'sub': lambda x, y: x - y,
            'div': lambda x, y: x / y,
            'mul': lambda x, y: x * y,
            'add': lambda x, y: x + y,
            'neg': lambda x: -x,
            'pow': lambda x, y: x ** y,
            'cos': lambda x: sp.cos(x),
            'inv': lambda x: x ** (-1),
            'sqrt': lambda x: sp.sqrt(x),
        }
        est_gp = SymbolicRegressor(population_size=5000,
                                   generations=50,
                                   function_set=function_set,
                                   stopping_criteria=0.0001,
                                   p_crossover=0.7, p_subtree_mutation=0.1,
                                   p_hoist_mutation=0.05, p_point_mutation=0.1,
                                   max_samples=0.9, verbose=1,
                                   parsimony_coefficient=0.01, random_state=0)
        est_gp.fit(X_train, Y_train)
        res_str_reduced = sp.simplify(sp.sympify(str(est_gp._program), locals=converter))
    elif SRtype == 'pysr':
        SR_model = PySRRegressor(
            binary_operators=["+", "-", "*", "/"],
            # binary_operators=["+", "-", "*", "/", "^"],
            # unary_operators=["sin", "cos", "exp", "log", "sqrt", "abs"],
            unary_operators=["exp", "sin", "cos"],
            nested_constraints={"exp": {"exp": 0, "sin": 0, "cos": 0}, "sin": {"exp": 0, "sin": 0, "cos": 0},
                                "cos": {"exp": 0, "sin": 0, "cos": 0}},
            # unary_operators=[ "exp"],
            # nested_constraints={"exp": {"exp": 0},},
            niterations=10,
            populations=50,
            population_size=100,
            early_stop_condition=(
                "stop_if(loss, complexity) = loss < 1e-4 && complexity < 20"
                # Stop early if we find a good and simple equation
            ),
            timeout_in_seconds=60 * 60 * 0.5,
            # ^ Alternatively, stop after 24 hours have passed.
            maxsize=20,
            # ^ Allow greater complexity.
            maxdepth=10,
            # ^ But, avoid deep nesting.
            loss="L1DistLoss()",
            denoise=True,
            temp_equation_file=True,
        )
        SR_model.fit(X_train, Y_train)

        res_str_reduced = [SR_model.sympy(i) for i in range(len(SR_model.equations_['equation']))][
                          :10]  # cut off, max complexity is 20

        # print(SR_model)
    elif SRtype == 'transformer':
        from transformer_sr.NSR_fast import FastNSR
        nsr = FastNSR(True)

        # To get best results make sure that your support inside the max and mix support
        max_supp = torch.max(X_train)
        min_supp = torch.min(X_train)

        num_vars = X_train.size(-1)
        X = X_train * (max_supp - min_supp) + min_supp

        prediction = nsr.run(X, torch.transpose(Y_train), dim=0)

        res_str_reduced = [nsr.sympy(i) for i in range(len(nsr.equations_['equation']))][
                          :10]  # cut off, max complexity is 20

        # print(SR_model)
    else:
        print("Unknown SRtype [%s] in performing symbolic regression" % SRtype)
        exit(1)

    return res_str_reduced, SR_model.predict(X_train)
