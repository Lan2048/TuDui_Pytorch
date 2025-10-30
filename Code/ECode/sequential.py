#以 SGD（随机梯度下降法）为例的优化器
import torch
import torchvision.datasets
from torch import nn, optim
from torch.nn import Conv2d, MaxPool2d, Linear, Flatten,Sequential
from torch.utils.data import DataLoader
from torchvision import transforms

dataset=torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=transforms.ToTensor())
dataloader = DataLoader(dataset, batch_size=1)

class TuDui(nn.Module):
    def __init__(self):
        super(TuDui, self).__init__()
        self.model1 = nn.Sequential(
            Conv2d(3, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 32, 5, padding=2),
            MaxPool2d(2),
            Conv2d(32, 64, 5, padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024, 64),
            Linear(64, 10),
        )

    def forward(self, x):
        return self.model1(x)

loss=nn.CrossEntropyLoss()
tudui = TuDui()

#设置优化器
optimizer = optim.SGD(tudui.parameters(), lr=0.01)

for epoch in range(20):
    # 在每一轮开始前将loss设置为0
    running_loss = 0.0
    # 该循环相当于只对数据进行了一轮学习
    for data in dataloader:
        imgs, targets = data
        outputs = tudui(imgs)
        result_loss = loss(outputs, targets)

        optimizer.zero_grad()
        # 把网络模型中每一个可以调节的参数对应梯度设置为0
        result_loss.backward()
        # backward反向传播求出每一个节点的梯度，是对result_loss，而不是 对loss
        optimizer.step()
        # 对每个参数进行调优
        running_loss += result_loss
    print(running_loss)

"""
#损失函数
import torch
from torch import nn
from torch.nn import L1Loss

input = torch.tensor([1,2,3],dtype=torch.float32)
target = torch.tensor([1,2,5],dtype=torch.float32)

inputs=torch.reshape(input,(1,1,1,3))
targets=torch.reshape(target,(1,1,1,3))

#loss=L1Loss() 取平均
#loss=L1Loss(reduction='sum') 求和
#loss=nn.MSELoss() 均方误差

#交叉熵，用来处理分类问题
x=torch.tensor([0.1,0.2,0.3])
y=torch.tensor([1])
x=torch.reshape(x,(1,3))

loss=nn.CrossEntropyLoss()
result=loss(x,y)
print(result)
"""