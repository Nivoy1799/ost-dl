# Deep Learning - OST FS2026

Exercises for the Deep Learning module at OST (Ostschweizer Fachhochschule).

## Problem 1: Neural Network from Scratch

Single neuron and a small neural network (2 hidden neurons) implemented from scratch using only NumPy.

### Setup

```bash
cd problem1/python
uv venv .venv
source .venv/bin/activate
uv pip install numpy matplotlib h5py
```

### Run

```bash
python neuron.py          # unit tests
python network.py         # unit tests
python train_neuron.py    # train single neuron (linearly separable data)
python train_network.py   # train network (non-separable data)
```
