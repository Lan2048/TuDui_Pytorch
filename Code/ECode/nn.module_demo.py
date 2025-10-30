#神经网络，卷积，池化层，非线性激活和线性层

#搭建神经网络
import torch
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Linear, Flatten
from torch.utils.tensorboard import SummaryWriter


class TuDui(nn.Module):
    def __init__(self):
        super(TuDui, self).__init__()
        self.conv1 = Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.maxpool1 = MaxPool2d(kernel_size=2)
        self.conv2 = Conv2d(in_channels=32, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.maxpool2 = MaxPool2d(kernel_size=2)
        self.conv3 = Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
        self.maxpool3 = MaxPool2d(kernel_size=2)
        self.flatten = Flatten()
        self.linear1 = Linear(in_features=1024, out_features=64)
        self.linear2 = Linear(in_features=64, out_features=10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.conv3(x)
        x = self.maxpool3(x)
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.linear2(x)
        return x

tudui = TuDui()

input = torch.ones((64,3,32,32))
output = tudui(input)
print(output.shape)

writer=SummaryWriter("./logs_seq")
writer.add_graph(tudui, input)
writer.close()
"""
#线性层-flatten摊平
import torch
import torchvision.datasets
from tensorboard.summary import Writer
from torch import nn
from torch.nn import Linear
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset=torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset=dataset, batch_size=64, drop_last=True)

class TuiDui(nn.Module):
    def __init__(self):
        super(TuiDui, self).__init__()
        self.linear1 = nn.Linear(196608, 10)

    def forward (self,x):
        output=self.linear1(x)
        return output

tudui=TuiDui()

for data in dataloader:
    imgs,targets=data
    print(imgs.shape)
    #摊平，将数据展成一行
    output=torch.flatten(imgs)
    print(output.shape)
    #通过线性层将196680个数据变成10个
    output=tudui(output)
    print(output.shape)

###

#非线性激活
#sigmoid
import torch
import torchvision
from torch import nn
from torch.utils.tensorboard import SummaryWriter

dataset=torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

class TuDui(nn.Module):
    def __init__(self):
        super(TuDui, self).__init__()
        self.sigmoid1 = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid1(x)
        return x

tudui = TuDui()
writer=SummaryWriter("./logs_sigmoid")
step=0

for data in dataloader:
    imgs,targets=data
    output=tudui(imgs)
    writer.add_images("input",imgs,step)
    writer.add_images("output",output,step)
    step+=1

writer.close()
###

#RELU
input=torch.tensor([[1,2,-3],[4,-5,6],[-7,8,9]])
torch.reshape(input,(-1,1,3,3))

class TuDui(nn.Module):
    def __init__(self):
        super(TuDui,self).__init__()
        self.relu1 = ReLU()

    def forward(self,input):
        output = self.relu1(input)
        return output

tudui = TuDui()
output = tudui(input)
print(output)
"""

"""
#池化
import torch
import torchvision.datasets
from torch import nn
from torch.utils.tensorboard import SummaryWriter

dataset=torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64)

class TuDui(nn.Module):
    def __init__(self):
        super(TuDui, self).__init__()
        self.maxpool1 = nn.MaxPool2d(3, ceil_mode=True)
    def forward(self, x):
        x = self.maxpool1(x)
        return x

tudui = TuDui()
writer=SummaryWriter("./logs_maxpool")
step=0

for data in dataloader:
    imgs,targets=data
    writer.add_images("input",imgs,step)
    output=tudui(imgs)
    writer.add_images("output",output,step)
    step+=1

writer.close()

###

input = torch.tensor([[1, 2, 3,0,1], [4, 5, 6,2,3], [7, 8, 9,10,1],[1,0,3,4,5],[2,6,7,4,5]],dtype=torch.float32)
input=torch.reshape(input,(-1,1,5,5))
print(input.shape)

class TuDui(nn.Module):
    def __init__(self):
        super(TuDui,self).__init__()
        self.maxpool1 = nn.MaxPool2d(3,ceil_mode=True)

    def forward(self,x):
        x = self.maxpool1(x)
        return x

tudui = TuDui()
output = tudui(input)
print(output)
"""

"""
#使用标准数据集的卷积示例
import torch
import torchvision
from torch import nn
from torch.nn import Conv2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset=torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset=dataset, batch_size=64, shuffle=True)

class Tuidui(nn.Module):
    def __init__(self):
        super(Tuidui,self).__init__()
        self.conv1 = Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)

    def forward(self, x):
        x = self.conv1(x)
        return x

tudui = Tuidui()
print(tudui)

Writer=SummaryWriter("../Elogs/logs")
step=0

for data in dataloader:

    imgs,targets=data
    output=tudui(imgs)

    print(imgs.shape)
    print(output.shape)

    output=torch.reshape(output,(-1,3,30,30))

    Writer.add_images("input",imgs,step)
    Writer.add_images("output",output,step)

    step+=1

Writer.close()

###
#卷积
import torch
import torch.nn.functional as F
#将二维矩阵转为tensor数据类型
input=torch.tensor([[1,2,3,4,5],[4,5,6,7,8],[7,8,9,10,11],[9,10,11,12,13],[12,13,14,15,16]])
kernel=torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
# 卷积核kernel
print(input.shape,kernel.shape)
#input：尺寸要求是batch，几个通道，高，宽（4个参数）
#weight：尺寸要求是输出，in_channels（groups一般为1），高，宽（4个参数）
# 尺寸只有高和宽，不符合要求
input=torch.reshape(input,(1,1,5,5))
kernel=torch.reshape(kernel,(1,1,3,3))
# 尺寸变换为四个数字
#通道数为1，batch大小为1
print(input.shape,kernel.shape)
# .conv2d(input:Tensor, weight:Tensor, stride)
#*stride（步进）*
#可以是单个数，或元组（sH,sW） — 控制横向步进和纵向步进
output=F.conv2d(input,kernel,stride=1)
print(output)
output=F.conv2d(input,kernel,stride=1,padding=1)
print(output)
"""

"""
模板
import torch.nn as nn
import torch.nn.functional as F
class Model(nn.Module): #搭建的神经网络 Model继承了 Module类（父类）
    def __init__(self): #初始化函数
        super(Model, self).__init__() #必须要这一步，调用父类的初始化函数
        self.conv1 = nn.Conv2d(1, 20, 5)
        self.conv2 = nn.Conv2d(20, 20, 5)
    def forward(self, x): #前向传播（为输入和输出中间的处理过程），x为输入
        x = F.relu(self.conv1(x)) #conv为卷积，relu为非线性处理
        return F.relu(self.conv2(x))


import torch
from torch import nn

class Tuidui(nn.Module):
    def __init__(self):
        super(Tuidui, self).__init__()

    def forward(self, input):
        output = input+1
        return output

tuidui = Tuidui()
output = tuidui(torch.tensor(1.0))
print(output)
"""