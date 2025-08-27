import numpy as np

np.random.seed(42)
data = np.random.randint(0, 500, size=100)
answers = data*4
data = (data - data.mean()) / data.std()
answers = (answers - data.mean()) / answers.std()


class NeuronToPredictGraph:
    def __init__(self):
        self.weight = np.random.uniform(0, 1)

    def mse_loss(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def check_result(self, a):
        return a * self.weight

    def train(self):
        epoch = 40
        print(f"Initial weights: {self.weight}")
        for i in range(epoch):
            predicted = self.check_result(data)
            loss = self.mse_loss(answers, predicted)
            dL_dpred = (2 / len(answers)) * (predicted - answers)  # Производная по предсказанию
            
            dpred_dw = data  # Производная предсказания по весу

            grad_w = np.dot(dL_dpred, dpred_dw)

            self.weight -= 0.1 * grad_w
            if i % 10 == 0:
                print(f'Epoch {i+1}, Loss: {loss:.15f}, weight: {self.weight * (2000.0 / 500.0)}')

        self.weight = self.weight * (2000.0 / 500.0)
        print(f"Final weights: {self.weight}")


neuro = NeuronToPredictGraph()


while True:
    a = input()
    if a == "train":
        neuro.train()
    elif a == "save":
        print("Enter file name: ")
        np.savez(input(), weight=neuro.weight)
        print("File successfully saved")
    elif a == "exit":
        break
    elif int(a):
        print(neuro.check_result(int(a)))
    else:
        print("unknown command")
