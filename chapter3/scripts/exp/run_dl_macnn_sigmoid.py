"""MACNN із сигмоїдою на виході другого шару воріт уваги (підрозділ 3.1, формула (3.19)).

У sktime 1.2.0 обидва повнозв'язні шари воріт блоку MACNN мають ту саму активацію activation_hidden (типово ReLU),
тому частина ваг воріт дорівнює нулю й мережа майже не навчається. Тут другий шар воріт кожного блоку має сигмоїду
(як у блоці «стиснення і збудження» Hu et al., 2018, і в коді авторів MACNN, github.com/wesley1001/MACNN); перший шар
воріт і активація після пакетної нормалізації — ReLU. Заміну MACNNBlock.forward виконує vol/dlv.py під час імпорту.
"""

import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
from sktime.networks.macnn import _macnn_torch as _M


def _forward_sigmoid(self, x):
    """MACNNBlock.forward sktime 1.2.0 із сигмоїдою на виході другого шару воріт (інше — без змін)."""
    x1 = torch.cat([conv(x) for conv in self.convs], dim=1)
    x1 = self.bn(x1)
    if self.activation is not None:
        x1 = self.activation(x1)
    x2 = self.global_pool(x1).squeeze(-1)
    x2 = self.fc1(x2)
    if self.activation is not None:
        x2 = self.activation(x2)
    x2 = torch.sigmoid(self.fc2(x2))  # ваги воріт уваги ∈ (0; 1)
    return x1 * x2.unsqueeze(-1)
