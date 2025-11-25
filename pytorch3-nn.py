import torch
import torchvision

from torchvision import transforms, datasets

train = datasets.MNIST('', train=True, download=True, transform=transforms.Compose([transforms.ToTensor()]))
test = datasets.MNIST('', train=True, download=True, transform=transforms.Compose([transforms.ToTensor()]))

trainset = torch.utils.data.DataLoader(train, batch_size=10, shuffle=True)
testset = torch.utils.data.DataLoader(test, batch_size=10, shuffle=False)

import torch.nn as nn # more like OOP
import torch.nn.functional as F # more like the functions

class Net(nn.Module):
	def __init__(self):
		super().__init__() #running the initialistion and whatever else code we put inside it  whenver we inherit the methods.
		self.fc1 = nn.Linear(784, 64) #we pass the flattened image of 28*28=784 as a single row of pixels
		self.fc2 = nn.Linear(64, 64)
		self.fc3 = nn.Linear(64, 64)
		self.fc4 = nn.Linear(64, 10) # we got 10 classes, so final layer has 10 as output

	def forward(self, x):
		x = F.relu(self.fc1(x)) #activation function by doing F.relu() over the net
		x = F.relu(self.fc2(x))
		x = F.relu(self.fc3(x))
		x = self.fc4(x)

		return F.log_softmax(x, dim=1)   #dim is similar to axis... which thing is the probablity distribution that you want the sum to be 1...

net = Net()
print(net)


X = torch.rand((28,28))
#print(X)

X = X.view(-1,28*28) #-1 specifies that this input will be of an unknown shape
output = net(X)

#print(output)

import torch.optim as optim


optimizer = optim.Adam(net.parameters(), lr=0.001)

EPOCHS = 3

for epoch in range(EPOCHS):
	for data in trainset:
		# data here is batch of featuresets and labels
		X, y = data
		net.zero_grad()
		output = net(X.view(-1, 28*28))
		loss = F.nll_loss(output, y)
		loss.backward()
		optimizer.step()
		
	print(loss)


correct = 0
total = 0

with torch.no_grad():
	for data in trainset:
		X, y = data
		output = net(X.view(-1, 28*28))
		for idx, i in enumerate(output):
			if torch.argmax(i) == y[idx]:
				correct += 1
			total += 1


print("Accuracy: ",round(correct/total, 3))  


import matplotlib.pyplot as plt
plt.imshow(X[1].view(28,28))
plt.show()

print(torch.argmax(net(X[0].view(-1, 28*28))[0]))
