import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F


import time


# device config
device =  torch.device('cuda' if torch.cuda.is_available() else 'cpu')

batch_size = 128

transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))]
)

train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
transform=transform, download=False)

test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False,
transform=transform, download=False)

X_train = torch.stack([img for img, _ in train_dataset]).to(device)
y_train = torch.tensor(train_dataset.targets, dtype=torch.long, device=device)

X_test = torch.stack([img for img, _ in test_dataset]).to(device)
y_test = torch.tensor(test_dataset.targets, dtype=torch.long, device=device)

train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

train_load = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

test_load = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)


classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.con1 = nn.Conv2d(3, 32, 5)   # CHANGED: 12 -> 32 filters. (32, 28, 28)
        self.bn1 = nn.BatchNorm2d(32)     # NEW --too learn
        self.pool = nn.MaxPool2d(2, 2)    # (32, 14, 14)
        self.con2 = nn.Conv2d(32, 64, 5)  # CHANGED: 24 -> 64 filters. (64, 10, 10) -> pool -> (64, 5, 5)
        self.bn2 = nn.BatchNorm2d(64)     # NEW --too learn

        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.drop = nn.Dropout(0.3)       # NEW --too learn
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 10)

    def forward_with_activations(self, out):
        conv1 = F.relu(self.bn1(self.con1(out)))
        out = self.pool(conv1)

        conv2 = F.relu(self.bn2(self.con2(out)))
        out = self.pool(conv2)

        out = torch.flatten(out, 1)
        out = self.drop(F.relu(self.fc1(out)))
        out = F.relu(self.fc2(out))
        out = F.relu(self.fc3(out))
        output = self.fc4(out)

        return output, {"conv1": conv1, "conv2": conv2}

    def forward(self, out):
        output, _ = self.forward_with_activations(out)
        return output


def augment(images):
    # mirror about half of the images
    flip = torch.rand(images.size(0), device=device) < 0.5
    images[flip] = images[flip].flip(3)

    # shift the batch by up to 4 pixels
    padded = F.pad(images, (4, 4, 4, 4), mode='reflect')
    top = torch.randint(0, 9, (1,)).item()
    left = torch.randint(0, 9, (1,)).item()
    return padded[:, :, top:top+32, left:left+32]


net = CNN().to(device)
epochs = 75
learning_rate = 0.05
loss_f = nn.CrossEntropyLoss()
optim = torch.optim.SGD(net.parameters(), lr=learning_rate,
                        momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

start_time = time.perf_counter()
net.train()

for epoch in range(epochs):
    run_loss = torch.zeros((), device=device)
    batches = torch.randperm(X_train.size(0), device=device).split(batch_size)

    for idx in batches:
        inputs = augment(X_train[idx])
        labels = y_train[idx]

        optim.zero_grad()
        loss = loss_f(net(inputs), labels)
        loss.backward()
        optim.step()
        run_loss += loss.detach()

    scheduler.step()  # lowers the learning rate a bit each epoch
    print(f"Epoch {epoch + 1} loss: {run_loss.item() / len(batches):.4f}")
    
torch.save(net.state_dict(), 'trained_net.pth')
torch.save(net.state_dict(), 'cifar10-cnn-visualizer/trained_net.pth')

net.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_load:
        outputs = net(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")
net.train()
print(f"learning rate: {learning_rate}\nbatch size: {batch_size}\nepochs: {epochs}")
