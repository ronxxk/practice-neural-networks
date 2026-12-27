import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# device config
device =  torch.device('cuda' if torch.cuda.is_available() else 'cpu')

input_size = 784
hidden_size = 128
hidden_sizel2 = 64
classes = 10
epochs = 75
batchsize = 1024
learning_rate = 0.001

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

train_dataset = torchvision.datasets.MNIST(root='./data', train=True,
transform=transforms.ToTensor(), download=True)

test_dataset = torchvision.datasets.MNIST(root='./data', train=False,
transform=transforms.ToTensor(), download=True)

train_load = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batchsize, shuffle=True)

test_load = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batchsize, shuffle=False)


X_train = train_dataset.data.reshape(-1, 784).float().to(device) / 255.0
y_train = train_dataset.targets.to(device)

X_test = test_dataset.data.reshape(-1, 784).float().to(device) / 255.0
y_test = test_dataset.targets.to(device)


class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, hidden_sizel2, classes):
        super(NeuralNet, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, hidden_sizel2)
        self.relul2 = nn.ReLU()
        self.l3 = nn.Linear(hidden_sizel2, classes)
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = self.relul2(out)
        out = self.l3(out)
        return out
    
model = NeuralNet(
    input_size=input_size,
    hidden_size=hidden_size,
    hidden_sizel2=hidden_sizel2,
    classes=classes
).to(device)

loss = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

import time 

print("CUDA available:", torch.cuda.is_available())
print("Selected device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    
print(next(model.parameters()).device)


n_steps = len(train_load)

start_time = time.perf_counter()

for epoch in range(epochs):

    model.train()

    permutation = torch.randperm(X_train.size(0), device=device)
    running_loss = 0.0

    for indices in permutation.split(batchsize):

        images = X_train[indices]
        labels = y_train[indices]

        optimizer.zero_grad()

        output = model(images)
        lossd = loss(output, labels)

        lossd.backward()
        optimizer.step()

        running_loss += lossd.item()

    epoch_loss = running_loss / len(permutation.split(batchsize))

    print(f"Epoch {epoch + 1}/{epochs} | Loss: {epoch_loss:.4f}")

torch.cuda.synchronize()

end_time = time.perf_counter()

print(f"Training: {end_time - start_time:.2f} seconds")

end_time = time.perf_counter()

print(f"Training: {end_time - start_time:.2f} seconds")

model.eval()

with torch.no_grad():

    output = model(X_test)

    test_loss = loss(output, y_test).item()

    predictions = torch.argmax(output, dim=1)

    accuracy = (predictions == y_test).float().mean().item() * 100

print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Test Loss: {test_loss:.4f}")