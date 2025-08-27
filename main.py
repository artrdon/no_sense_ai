import numpy as np
'''
# Генерируем искусственные данные: площадь квартиры (м²) -> цена (в условных единицах)
# Предположим, что цена = 500 * площадь + 100 (и немного шума)
np.random.seed(42)  # Для воспроизводимости результатов
areas = np.random.randint(50, 200, size=100)  # 100 случайных площадей от 50 до 200 м²
true_prices = 500 * areas + 100 + np.random.randn(100) * 1000  # Цены с шумом

# Нормализуем данные для стабильности обучения (очень важный шаг!)
areas_normalized = (areas - np.mean(areas)) / np.std(areas)
prices_normalized = (true_prices - np.mean(true_prices)) / np.std(true_prices)

# Разделим данные на обучающие и тестовые (80/20)
split_idx = int(0.8 * len(areas))
train_X, test_X = areas_normalized[:split_idx], areas_normalized[split_idx:]
train_y, test_y = prices_normalized[:split_idx], prices_normalized[split_idx:]

print(f"areas: {areas}, areas length: {len(areas)}")
print(f"areas_normalized: {areas_normalized}, areas normalized length: {len(areas)}")


# Создаем класс нашего одного нейрона (линейная регрессия)
class SingleNeuron:
    def __init__(self):
        # Инициализируем веса случайными маленькими числами
        self.weight = np.random.randn()
        self.bias = np.random.randn()

    def forward(self, X):
        """Прямое распространение: предсказание сети"""
        return self.weight * X + self.bias

    def mse_loss(self, y_true, y_pred):
        """Вычисление среднеквадратичной ошибки"""
        return np.mean((y_true - y_pred) ** 2)

    def train(self, X, y, learning_rate=0.1, epochs=100):
        """Процесс обучения с помощью градиентного спуска"""
        losses = []

        for epoch in range(epochs):
            # Прямое распространение
            predictions = self.forward(X)
            loss = self.mse_loss(y, predictions)
            losses.append(loss)

            # ОБРАТНОЕ РАСПРОСТРАНЕНИЕ ОШИБКИ - СЕРДЦЕ НЕЙРОСЕТИ!
            # Вычисляем градиенты (производные ошибки по весам)
            dL_dpred = 2 * (predictions - y) / len(y)  # Производная по предсказанию
            dpred_dw = X  # Производная предсказания по весу
            dpred_db = 1  # Производная предсказания по смещению

            # Цепное правило: dL/dw = dL/dpred * dpred/dw
            grad_w = np.dot(dL_dpred, dpred_dw)
            grad_b = np.sum(dL_dpred * dpred_db)

            # ОБНОВЛЕНИЕ ВЕСОВ - делаем шаг в противоположную сторону градиента
            self.weight -= learning_rate * grad_w
            self.bias -= learning_rate * grad_b

            if epoch % 10 == 0:
                print(f'Epoch {epoch}, Loss: {loss:.15f}')

        return losses


# Создаем и обучаем нейрон
neuron = SingleNeuron()
print(f"Начальные веса: w={neuron.weight:.4f}, b={neuron.bias:.4f}")

losses = neuron.train(train_X, train_y, learning_rate=0.1, epochs=100)

print(f"Обученные веса: w={neuron.weight:.4f}, b={neuron.bias:.4f}")

# Проверяем на тестовых данных
test_predictions = neuron.forward(test_X)
test_loss = neuron.mse_loss(test_y, test_predictions)
print(f"Ошибка на тестовых данных: {test_loss:.4f}")


# Денормализуем предсказания для понятного отображения
def denormalize_price(normalized_price):
    return normalized_price * np.std(true_prices) + np.mean(true_prices)


# Предскажем цену для квартиры 100 м²
area_to_predict = 100
area_normalized = (area_to_predict - np.mean(areas)) / np.std(areas)
predicted_price_normalized = neuron.forward(area_normalized)
predicted_price = denormalize_price(predicted_price_normalized)

print(f"\nПредсказание для квартиры {area_to_predict} м²:")
print(f"Предсказанная цена: {predicted_price:.2f}")
print(f"Ожидаемая цена (по формуле): {500 * area_to_predict + 100:.2f}")
'''

np.random.seed(42)
data = np.random.randint(0, 500, size=100)
answers = data*4
#print(data)
#print(answers)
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
            #dL_dpred = 2 * (predicted - answers) / len(answers)  # Производная по предсказанию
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

#print(neuro.mse_loss(4, 16))

