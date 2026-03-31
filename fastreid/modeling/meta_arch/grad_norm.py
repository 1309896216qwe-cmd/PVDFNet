"""
@Author  ：Euphoria-zy
@Description：grad norm for multi-task learning
@Date    ：2024/4/9 21:19
"""
import torch
import torch.nn as nn
from torch.optim import Adam


class SimpleGradNorm(nn.Module):
    def __init__(self, task_nums, model, alpha=1.0, beta=0.5):
        super(SimpleGradNorm, self).__init__()
        task_weights = [1.0 for _ in range(len(task_nums))]
        # 将task_weights封装为参数,会被优化器跟踪
        self.task_weights = nn.Parameter(torch.tensor(task_weights, dtype=torch.float32), requires_grad=True)
        self.model = model
        self.alpha = alpha
        self.beta = beta
        self.optimizer = Adam([self.task_weights], lr=1e-3)

    def forward(self, task_loss_list):
        # 计算梯度
        self.zero_grad()
        # 计算各任务损失的梯度
        grads = [torch.autograd.grad(loss, self.model.parameters(), create_graph=True) for loss in task_loss_list]

        # 计算梯度范数并更新权重
        task_weights = self.task_weights.data
        grad_norms = [torch.norm(torch.stack([torch.norm(grad, dim=tuple(range(1, grad.dim()))) for grad in g]), dim=0)
                      for g in grads]
        avg_grad_norm = torch.mean(torch.stack(grad_norms))
        loss = sum(task_weights[i] * (grad_norms[i] / avg_grad_norm) ** self.alpha for i in range(len(task_loss_list)))
        loss += self.beta * torch.sum(torch.log(task_weights))

        loss.backward()
        self.optimizer.step()

class GradNorm(nn.Module):
    def __init__(self, task_weights, model, alpha=1.0, beta=0.5):
        super(GradNorm, self).__init__()
        # 将task_weights封装为参数,会被优化器跟踪
        self.task_weights = nn.Parameter(torch.tensor(task_weights, dtype=torch.float32), requires_grad=True)
        self.model = model
        self.alpha = alpha
        self.beta = beta
        self.optimizer = Adam([self.task_weights], lr=1e-3)

    def forward(self, inputs, targets):
        # 假设 inputs 和 targets 是包含多个任务的输入和目标
        # 你可以根据模型的结构和输入来拆分 inputs 和 targets

        # 这里是一个简化的例子，仅用于说明
        # 假设有两个任务，第一个任务的输入是 inputs[0]，目标是 targets[0]
        # 第二个任务的输入是 inputs[1]，目标是 targets[1]
        task_outputs = [self.model(input_) for input_ in inputs]
        # 多任务损失
        task_losses = [criterion(output, target) for criterion, output, target in
                       zip(self._get_criterions(), task_outputs, targets)]

        # 计算梯度
        self.zero_grad()
        # 计算各任务损失的梯度
        grads = [torch.autograd.grad(loss, self.model.parameters(), create_graph=True) for loss in task_losses]

        # 计算梯度范数并更新权重
        task_weights = self.task_weights.data
        grad_norms = [torch.norm(torch.stack([torch.norm(grad, dim=tuple(range(1, grad.dim()))) for grad in g]), dim=0)
                      for g in grads]
        avg_grad_norm = torch.mean(torch.stack(grad_norms))
        loss = sum(task_weights[i] * (grad_norms[i] / avg_grad_norm) ** self.alpha for i in range(len(task_losses)))
        loss += self.beta * torch.sum(torch.log(task_weights))

        loss.backward()
        self.optimizer.step()

        # 返回所有任务的损失
        return task_losses

    def _get_criterions(self):
        # 这里应该根据你的任务来定义损失函数，例如均方误差、交叉熵等
        # 假设有两个任务，都使用均方误差损失
        return [nn.MSELoss() for _ in range(len(self.task_weights))]