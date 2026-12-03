"""Архитектуры и обучение нейронных сетей на PyTorch."""

from .config import SEED

import torch
from torch import nn


class RegressionNet(nn.Module):
    """Персептрон, MLP или глубокая сеть с остаточными связями."""

    def __init__(self, kind, horizon, width, activation, depth):
        super().__init__()
        activation_class = {
            'identity': nn.Identity,
            'tanh': nn.Tanh,
            'leaky_relu': nn.LeakyReLU,
            'silu': nn.SiLU,
            'relu': nn.ReLU,
        }[activation]
        self.kind = kind

        if kind == 'Perceptron':
            self.net = nn.Sequential(nn.Linear(5, horizon), activation_class())
        elif kind == 'MLP':
            layers = []
            input_size = 5
            for _ in range(depth):
                layers += [nn.Linear(input_size, width), activation_class()]
                input_size = width
            self.net = nn.Sequential(*layers, nn.Linear(input_size, horizon))
        else:
            self.entry = nn.Linear(5, width)
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(width, width),
                    activation_class(),
                    nn.Linear(width, width),
                )
                for _ in range(depth)
            ])
            self.act = activation_class()
            self.head = nn.Linear(width, horizon)
            self.skip = nn.Linear(5, horizon)

    def forward(self, x):
        if self.kind != 'ResNet':
            return self.net(x)

        # Остаточные блоки и прямое линейное соединение с выходом.
        hidden = self.act(self.entry(x))
        for block in self.blocks:
            hidden = hidden + 0.5 * block(hidden)
        return self.head(hidden) + self.skip(x)


def get_configs(kind):
    """Конфигурации: ширина, активация, глубина, lr, loss, optimizer."""
    if kind == 'Perceptron':
        return [
            (5, activation, 1, lr, loss, optimizer)
            for activation in ('identity', 'tanh', 'leaky_relu')
            for lr, loss, optimizer in (
                (0.01, 'MSE', 'Adam'), (0.005, 'MAE', 'AdamW')
            )
        ]
    if kind == 'MLP':
        return [
            (32, 'tanh', 2, 0.003, 'MSE', 'Adam'),
            (64, 'silu', 2, 0.003, 'MSE', 'Adam'),
            (48, 'leaky_relu', 3, 0.002, 'MAE', 'AdamW'),
            (32, 'relu', 1, 0.003, 'MSE', 'Adam'),
        ]
    return [
        (32, 'silu', 2, 0.002, 'MSE', 'Adam'),
        (48, 'leaky_relu', 3, 0.001, 'MAE', 'AdamW'),
        (32, 'tanh', 3, 0.003, 'MSE', 'Adam'),
    ]


def train_neural_network(kind, horizon, features, targets, masks):
    """Подобрать параметры сети и восстановить состояние лучшей эпохи."""
    X = torch.tensor(features, dtype=torch.float32)
    Y = torch.tensor(targets, dtype=torch.float32)
    train_mask, val_mask, _ = masks
    X_train, Y_train = X[train_mask], Y[train_mask]
    X_val, Y_val = X[val_mask], Y[val_mask]

    best = None
    attempts = []
    for width, activation, depth, lr, loss_name, optimizer_name in get_configs(kind):
        torch.manual_seed(SEED)
        model = RegressionNet(kind, horizon, width, activation, depth)
        optimizer_class = (
            torch.optim.Adam if optimizer_name == 'Adam' else torch.optim.AdamW
        )
        optimizer = optimizer_class(model.parameters(), lr=lr)
        loss_function = nn.MSELoss() if loss_name == 'MSE' else nn.L1Loss()
        history = []
        best_score = float('inf')
        best_state = None

        for epoch in range(1, 181):
            model.train()
            for batch_indices in torch.randperm(len(X_train)).split(128):
                optimizer.zero_grad()
                loss = loss_function(model(X_train[batch_indices]), Y_train[batch_indices])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                train_prediction = model(X_train)
                val_prediction = model(X_val)
                score = float((val_prediction - Y_val).abs().mean())
                history.append([
                    epoch,
                    float(loss_function(train_prediction, Y_train)),
                    float(loss_function(val_prediction, Y_val)),
                    float((train_prediction - Y_train).abs().mean()),
                    score,
                ])

            if score < best_score:
                best_score = score
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                best_epoch = epoch

        params = dict(
            width=width,
            activation=activation,
            depth=depth,
            lr=lr,
            loss=loss_name,
            optimizer=optimizer_name,
            epochs=best_epoch,
            batch=128,
        )
        attempts.append([params, best_score])

        if best is None or best_score < best[0]:
            model.load_state_dict(best_state)
            best = (best_score, model, params, history)

    _, model, params, history = best
    with torch.no_grad():
        prediction = model(X).numpy()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return prediction, params, history, parameter_count, attempts
