import torchvision.datasets
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from Code.modelCode.model import *
from torch import nn, optim
from torch.utils.data import DataLoader
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#加载数据集
train_data=torchvision.datasets.CIFAR10(root='./dataset', train=True, download=True, transform=transforms.ToTensor())
test_data=torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=transforms.ToTensor())
train_data_size=len(train_data)
test_data_size=len(test_data)
print("train_data_size:{}".format(train_data_size))
print("test_data_size:{}".format(test_data_size))
train_loader = DataLoader(train_data, batch_size=64)
test_loader = DataLoader(test_data, batch_size=64)
#创建模型
tudui = TuDui().to(device)
loss_fn = nn.CrossEntropyLoss().to(device)
learning_rate = 1e-2
optimizer = optim.SGD(tudui.parameters(), lr=learning_rate)
#设置参数
total_train_step = 0
total_test_step = 0
epoch = 10
#与TensorBoard结合
writer = SummaryWriter("../../Elogs/logs/log_train")
#开始训练
for epoch in range(epoch):
    tudui.train()
    #进行训练
    print("----------第{}轮训练开始-----------".format(epoch + 1))
    for data in train_loader:
        imgs,targets=data
        imgs=imgs.to(device)
        targets=targets.to(device)
        output=tudui(imgs)
        loss = loss_fn(output, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_step += 1
        if total_train_step % 100 == 0:
            print("训练次数：{},loss：{}".format(total_train_step, loss.item()))
            writer.add_scalar("train_loss", loss.item(), total_train_step)
    #进行测试
    total_test_loss=0
    total_accuracy=0
    with torch.no_grad():
        tudui.eval()
        for data in test_loader:
            imgs,targets=data
            imgs = imgs.to(device)
            targets = targets.to(device)
            output=tudui(imgs)
            loss = loss_fn(output, targets)
            accuracy = (output.argmax(1) == targets).sum()
            total_test_loss += loss.item()
            total_accuracy += accuracy.item()
    print("整体测试集上的Loss：{}".format(total_test_loss))
    print("整体测试集上的正确率：{}".format(total_accuracy/test_data_size))
    writer.add_scalar("test_loss", total_test_loss, total_test_step)
    writer.add_scalar("accuracy", total_accuracy/test_data_size, total_test_step)
    total_test_step += 1
    #保存模型
    torch.save(tudui,"tudui_{}.pth".format(epoch))
    print("model saved")
    tudui.train()
writer.close()