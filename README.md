# Federated averaging with non-IID data

Run federated averaging (FedAvg) on clients with different data
distributions. This NumPy implementation lets you compare training when
examples are spread evenly across clients and when they are concentrated.

## Why

When training data lives on user devices and is private (photos,
messages, keystrokes), you cannot aggregate it on a server. Federated
learning inverts the flow:

1. the server dispatches the current global model to each device;
2. each device trains locally on its own private data;
3. only the updated *weights* travel back;
4. the server aggregates all client models into a new global model,
   and the round repeats.

Private data never leaves the device, and most compute moves to the
edge. But real client datasets are biased by personal behavior -- one
phone is full of pet photos, another of cars -- so each client sees a
skewed slice of the class distribution. This lab simulates that skew
with a **Dirichlet(alpha) partition** of the sklearn digits dataset
(small alpha = each client dominated by a few classes) and compares
three runs round by round:

- centralized training (upper bound, all data pooled),
- FedAvg with IID client splits,
- FedAvg with the non-IID Dirichlet split.

Expected result: IID FedAvg tracks the centralized curve closely, while
non-IID FedAvg converges slower and noisier -- each round's local updates
pull toward each client's biased distribution before the average reins
them back in. The script prints per-client class histograms so you can
see exactly how skewed the shards are.

## Code map

| File | Responsibility |
| --- | --- |
| `fedavg.py` | Everything: numpy softmax-regression model, client-side local SGD, server-side weighted averaging, IID and Dirichlet partitioners, three-way experiment, table + optional plot. |
| `requirements.txt` | numpy, scikit-learn (bundled digits dataset -- no downloads), matplotlib for `--plot`. |

## Architecture

![Federated averaging with non-IID data · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python fedavg.py                            # 10 clients, 30 rounds, alpha=0.1
python fedavg.py --alpha 0.05 --clients 20  # harsher skew
python fedavg.py --plot                     # also writes fedavg_accuracy.png
```

## Further reading

- McMahan et al., *Communication-Efficient Learning of Deep Networks
  from Decentralized Data* (the FedAvg paper):
  <https://arxiv.org/abs/1602.05629>
- [Flower](https://github.com/adap/flower), an open-source federated
  learning framework, for going beyond this single-file simulation.
