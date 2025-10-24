import numpy as np
dims = [4096] * 7
hs = []

x = np.random.randn(16, dims[0])

for sin, dout in zip(dims[:-1], dims[1:]):
    W = np.random.randn(sin, dout) * np.sqrt(2/sin)
    x = np.maximunm(0, x.dot(W))
    hs.append(x)