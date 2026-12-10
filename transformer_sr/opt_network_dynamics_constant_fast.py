import time
from tqdm import tqdm
import numpy as np

import torch
import sympy as sp
import sympytorch

import copy
import pickle
import torchdiffeq as ode

from torch_scatter import scatter_sum


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(
                f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        # torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


class SymPyModule_BatchX(sympytorch.SymPyModule):
    pass

    def forward(self, symbols) -> torch.Tensor:
        # symbols: List[{'x_1':...,},{'x_1':...},,,],
        # length of symbols is the number of equations
        out = []
        for i in range(len(self._nodes)):
            out.append(self._nodes[i](symbols[i]))
        # out = [node(symbols) for node in self._nodes]
        out = torch.broadcast_tensors(*out)
        return torch.stack(out, dim=-1)  # [#points, #eqs]


def opt_constant_batch(expressions_batch, data, device):
    X = data['x'].to(device)  # [#eqs, #points, dim]
    Y = data['y'].to(device)  # [#eqs, #points, 1]
    Y = Y.squeeze(-1).permute(1, 0)  # [#points, #eqs]

    input_params_batch = []
    for e_i in range(len(expressions_batch)):
        ##
        input_params = {}
        for dim_i in range(X.size(-1)):
            input_params['x_%s' % (dim_i + 1)] = X[e_i, :, dim_i]
        input_params_batch.append(input_params)

    ##
    # mod = sympytorch.SymPyModule(expressions=expressions_batch).to(device)
    mod = SymPyModule_BatchX(expressions=expressions_batch).to(device)

    # for p in mod.parameters():
    #    print(p)

    optim = torch.optim.Adam(mod.parameters(), lr=5e-2)
    # optim = torch.optim.SGD(mod.parameters(), lr=1e-1)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, factor=0.9, patience=20)

    num_epochs = 100000
    patience = 50
    early_stopping = EarlyStopping(patience=patience, verbose=False, delta=1e-4)

    aa = time.time()

    for epoch in tqdm(range(num_epochs)):
        mod.train()

        optim.zero_grad()

        # out = mod(**input_params)  # out has shape (200, 2)
        # out = mod(**input_params)
        out = mod(copy.deepcopy(input_params_batch))  # [#points, #eqs]
        # out = mod(input_params_batch)
        # print(out)

        # loss = torch.sum(torch.mean((out - y_truth) ** 2, dim=0))
        # loss_each = torch.mean((out - Y) ** 2, dim=0)
        loss_each = torch.log(torch.mean((out - Y) ** 2, dim=0) + 1.)
        # loss = torch.mean(loss_each)
        loss = torch.mean(loss_each)
        # loss = torch.sum(torch.mean(torch.abs(out - y_truth)/torch.abs(y_truth), dim=0))

        # print(loss_each)

        loss.backward()

        optim.step()  ## update paramters

        lr_scheduler.step(loss.item())

        early_stopping(loss.item(), mod)

        if early_stopping.early_stop or epoch >= num_epochs - 1:
            print('epoch #%s, loss = %.5f, time cost = %.2f' % (epoch, loss.item(), time.time() - aa))
            if early_stopping.early_stop:
                print("Early stopping")
            return [str(expr_i) for expr_i in mod.sympy()], loss_each.detach().exp().cpu().numpy() - 1.


# ------------------------------------------------------------------------------
#
#         test_opt_constant_batch
#
# ------------------------------------------------------------------------------

def test_opt_constant_batch():
    def sample_uniform(min_=-5, max_=5):
        return np.random.rand() * (max_ - min_) + min_

    n = 25
    expressions = ["%.4f * cos(x_1) + %.4f + %.4f * cos(x_2) + %.4f " % (
        sample_uniform(), sample_uniform(), sample_uniform(), sample_uniform()),
                   "%.4f * sin(x_1) + %.4f + %.4f * sin(x_2) + %.4f" % (
                       sample_uniform(), sample_uniform(), sample_uniform(), sample_uniform()),
                   "%.4f * x_1**2 + %.4f * x_1 + %.4f + %.4f * x_2**2 + %.4f * x_2 + %.4f" % (
                       sample_uniform(), sample_uniform(), sample_uniform(), sample_uniform(), sample_uniform(),
                       sample_uniform()),
                   "%.4f * x_1 + %.4f + %.4f * x_2 + %.4f" % (
                       sample_uniform(), sample_uniform(), sample_uniform(), sample_uniform()),
                   ] * n
    expressions = [sp.simplify(e) for e in expressions]

    support_max = 10.0
    support_min = -10.0

    # x_ = torch.rand(4*n, 500, 2) * (support_max - support_min) + support_min

    x_ = torch.rand(4, 500, 2).repeat(n, 1, 1) * (support_max - support_min) + support_min

    # ground truth
    y_truth = torch.cat([x_[0].cos().sum(-1).unsqueeze(0),
                         -x_[1].sin().sum(-1).unsqueeze(0),
                         (-0.5 * x_[2] ** 2 - x_[2]).sum(-1).unsqueeze(0),
                         (-0.5 * x_[3] ** 2 - x_[3]).sum(-1).unsqueeze(0),
                         ] * n, dim=0).view(4 * n, 500, 1)

    data = {
        'x': x_,  # [#eqs, #points, dim]
        'y': y_truth  # [#eqs, #points, 1]
    }

    opt_sympy = opt_constant_batch(expressions, data, device)

    print(opt_sympy)


##====================================================================================
##
##                    LearnableNetDynamicsEquations
##
##====================================================================================
class LearnableNetDynamicsEquations(torch.nn.Module):
    def __init__(self, fs, gs):
        super(LearnableNetDynamicsEquations, self).__init__()
        self.fs = fs
        self.gs = gs
        self.model_equations_f = SymPyModule_BatchX(expressions=fs)
        self.model_equations_g = SymPyModule_BatchX(expressions=gs)
        self.adj = None

    def update(self, adj):
        self.adj = adj

    def forward(self, t, x):  # How to use t?
        # x: [b, #nodes, d]

        input_params_batch_f = []
        for e_i in range(len(self.fs)):
            ##
            input_params_f = {}
            for dim_i in range(x.size(-1)):
                input_params_f['x_1_%s' % (dim_i)] = x[e_i, :, dim_i]
            input_params_batch_f.append(input_params_f)

        pre_diff_self = self.model_equations_f(input_params_batch_f).t().unsqueeze(-1)  # [#nodes, b] -> [b, #nodes, 1]

        row, col = self.adj
        x_i_j_in = torch.cat([x[:, col.long(), :], x[:, row.long(), :]], dim=-1)

        input_params_batch_g = []
        for e_i in range(len(self.gs)):
            ##
            input_params_g = {}
            for dim_i in range(x_i_j_in.size(-1)):
                if dim_i < x.size(-1):
                    input_params_g['x_1_%s' % (dim_i % x.size(-1))] = x_i_j_in[e_i, :, dim_i]
                else:
                    input_params_g['x_2_%s' % (dim_i % x.size(-1))] = x_i_j_in[e_i, :, dim_i]
            input_params_batch_g.append(input_params_g)

        pre_diff_interaction = self.model_equations_g(input_params_batch_g).t().unsqueeze(
            -1)  # [#edges, b] -> [b, #edges, 1]

        out_dynamics = pre_diff_self + scatter_sum(pre_diff_interaction, col.long(), dim=1,
                                                   dim_size=pre_diff_self.size(1))  # [b, #nodes, 1]
        # print('.', end='\r\n')
        out_dynamics = torch.nan_to_num(out_dynamics, nan=0.0, posinf=1e20, neginf=-1e20)
        # out_dynamics = torch.nan_to_num(out_dynamics, nan=0.0, posinf=0, neginf=0)

        return out_dynamics  ## [b, #nodes, 1]


class OptNetDynamicsConstantBatch:
    def __init__(
            self,
            expressions_batch_f,
            expressions_batch_g,
    ):
        assert len(expressions_batch_f) == len(expressions_batch_g)
        self.num_func = len(expressions_batch_f)
        self.ode_func = LearnableNetDynamicsEquations(expressions_batch_f, expressions_batch_g).to(device)
        self.params = {'lr': 5e-2}

        self.num_epochs = 100000
        self.early_stopping_patience = 50

        # params for odeint
        self.adjoint = True
        self.rtol = 1e-3
        self.atol = 1e-6
        # self.rtol = 1e-1
        # self.atol = 1e-2
        self.method = 'dopri5'
        # self.method = 'rk4'

    def ode_integration(self, vt, x):

        integration_time_vector = vt.type_as(x)
        self.ode_func.update(self.adj)

        if self.adjoint:
            out = ode.odeint_adjoint(self.ode_func,
                                     x, integration_time_vector,
                                     rtol=self.rtol, atol=self.atol, method=self.method)
        else:
            out = ode.odeint(self.ode_func,
                             x, integration_time_vector,
                             rtol=self.rtol, atol=self.atol, method=self.method)
        # the size of out should be confirmed later
        return out.permute(1, 0, 2, 3)  # [#steps, b, #nodes, d] -> [b, #steps, #nodes, d]

    def model_predict(self, adj, X0=None, t_target=None):
        self.adj = adj

        # [b, #steps, #nodes, d]
        pre_states = self.ode_integration(t_target, X0)

        return pre_states

    def train(self, batch_data, add_str=""):
        # for testing
        adj = batch_data['adj'].to(device)
        X0 = batch_data['X0'].to(device)
        t_target = batch_data['t_target'].to(device)
        obs_mask = batch_data['obs_mask'].to(device)
        obs_state = batch_data['obs_state'].to(device)

        X0 = X0.unsqueeze(0).repeat(self.num_func, 1, 1)
        # obs_mask = obs_mask.unsqueeze(0).repeat(self.num_func, 1, 1, 1)
        obs_state = obs_state.unsqueeze(0).repeat(self.num_func, 1, 1, 1)

        t_target_for_test = batch_data['t_target_for_test'].to(device)

        indices_t_target = []
        for tt in t_target:
            for t_idx in range(t_target_for_test.size(0)):
                if tt == t_target_for_test[t_idx]:
                    indices_t_target.append(t_idx)
                    break
        indices_t_target = torch.Tensor(indices_t_target).to(device)

        # for p in self.ode_func.parameters():
        #     print(p)

        optim = torch.optim.Adam(self.ode_func.parameters(), lr=self.params['lr'])
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, factor=0.9, patience=20)
        early_stopping = EarlyStopping(patience=self.early_stopping_patience, verbose=False, delta=1e-4)

        aa = time.time()

        for epoch in tqdm(range(self.num_epochs)):

            self.ode_func.train()

            optim.zero_grad()

            # [b, #steps, #nodes, d]
            pre_states = self.model_predict(adj, X0=X0, t_target=t_target)

            # print('pre_states.size=', pre_states.size())

            loss_each = torch.mean(torch.abs(
                 pre_states[:, obs_mask.long()[indices_t_target.long()] == 1] - \
                 obs_state[:, indices_t_target.long()][:, obs_mask.long()[indices_t_target.long()] == 1]), dim=-1)\
                         / torch.mean(torch.abs(obs_state[:, indices_t_target.long()][:, obs_mask.long()[indices_t_target.long()] == 1]), dim=-1)

            #loss_each = torch.mean((pre_states[:, obs_mask.long()[indices_t_target.long()] == 1] - \
            #                        obs_state[:, indices_t_target.long()][:,
            #                        obs_mask.long()[indices_t_target.long()] == 1]) ** 2, dim=-1)

            loss_each = torch.nan_to_num(loss_each, nan=0.0, posinf=0, neginf=0)

            #loss_each = torch.log(loss_each + 1.)

            loss = torch.mean(loss_each)

            # 

            loss.backward()
            
            print(loss_each.detach())
            
            #print(loss_each.detach().exp().cpu().numpy() - 1.)

            optim.step()  ## update paramters

            lr_scheduler.step(loss.item())

            early_stopping(loss.item(), self.ode_func)

            if early_stopping.early_stop or epoch >= self.num_epochs - 1:
                print('epoch #%s, loss = %.5f, time cost = %.2f' % (epoch, loss.item(), time.time() - aa))
                if early_stopping.early_stop:
                    print("Early stopping")
                # return [str(expr_i) for expr_i in mod.sympy()], loss_each.detach().exp().cpu().numpy() - 1.
                return [(str(self.ode_func.model_equations_f.sympy()[expr_i]),
                         str(self.ode_func.model_equations_g.sympy()[expr_i])) for expr_i in
                        range(
                            len(self.ode_func.model_equations_f.sympy()))], loss_each.detach().exp().cpu().numpy() - 1.


def test_OptNetDynamicsConstantBatch():
    # load data
    fname = 'test_data_on_Heat.pickle'
    with open(fname, 'rb') as f:
        batch_data = pickle.load(f)

    def sample_uniform(min_=-1, max_=1):
        return np.random.rand() * (max_ - min_) + min_

    expressions_f = ["0.01 * x_1_0 + 0.1",
                     "%.4f * sin(x_1_0) + %.4f" % (sample_uniform(), sample_uniform(),),
                     "0.001 * x_1_0**2 + %.4f * x_1_0 + %.4f" % (sample_uniform(), sample_uniform(),),
                     "%.4f" % (sample_uniform()),
                     ] * 1
    expressions_g = ["%.4f * x_1_0 + %.4f * x_2_0" % (sample_uniform(), sample_uniform(),),
                     "%.4f * sin(x_1_0) + %.4f * x_2_0" % (sample_uniform(), sample_uniform(),),
                     "%.4f * x_1_0 +  %.4f * x_2_0 + %.4f" % (sample_uniform(), sample_uniform(), sample_uniform(),),
                     "%.4f * x_2_0" % (sample_uniform()),
                     ] * 1
    expressions_f = [sp.simplify(e) for e in expressions_f]
    expressions_g = [sp.simplify(e) for e in expressions_g]

    opt = OptNetDynamicsConstantBatch(expressions_f, expressions_g)

    opt_sympy = opt.train(batch_data)

    print(opt_sympy)


if __name__ == "__main__":
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

    # device = torch.device("cpu")

    print(device)

    #test_opt_constant_batch()
    test_OptNetDynamicsConstantBatch()
