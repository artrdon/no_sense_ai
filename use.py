import numpy as np


class NeuronToPredictGraph:
    def __init__(self):
        data = np.load("filename.npz")
        self.weight = data["weight"]

    def check_result(self, a):
        return a * self.weight


neuro = NeuronToPredictGraph()
while True:
    a = input()
    if a == "exit":
        break
    elif int(a):
        print(neuro.check_result(int(a)))
    else:
        print("unknown command")
