from torch import nn


class Reshape(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.shape = args

    def forward(self, x):
        # If the last batch is smaller than the configured batch size, reshape
        # with the runtime batch dimension instead of a fixed batch dimension.
        return x.view(self.shape)
