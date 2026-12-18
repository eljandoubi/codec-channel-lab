"""Neural speech codecs on damaged bitstreams, and a receiver-side repair."""

import sys

import torch

if sys.platform == "darwin":
    # The oneDNN LSTM path fails on macOS arm64 with "could not create a primitive".
    torch.backends.mkldnn.enabled = False
