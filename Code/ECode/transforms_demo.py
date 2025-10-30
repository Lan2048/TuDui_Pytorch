#使用transforms&使用数据集

from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

img_path= r"/img/train/ants/0013035.jpg"
img=Image.open(img_path)

tensor_trans=transforms.ToTensor()
#从工具箱transforms里取出ToTensor类，返回 tensor_trans对象
tensor_img=tensor_trans(img)
#创建出tensor_trans后，传入其需要的参数，即可返回结果

writer=SummaryWriter("../../Elogs/logs")
writer.add_image("tensor_image",tensor_img)

print(tensor_img[0][0][0])
trans_norm=transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
img_norm=trans_norm(tensor_img)
print(img_norm[0][0][0])
writer.add_image("norm_image",img_norm)
#标准化
#output[channel] = (input[channel] - mean[channel]) / std[channel]

print(tensor_img[0][0][0])
trans_norm=transforms.Normalize([6,3,2],[9,3,5])
img_norm=trans_norm(tensor_img)
print(img_norm[0][0][0])
writer.add_image("norm_image",img_norm,2)

print(img.size)
trans_resize=transforms.Resize((224,224))
img_resize=trans_resize(img)
#resize的使用

print(img_resize.size)
img_resize_tensor=tensor_trans(img_resize)
writer.add_image("resize_image",img_resize_tensor)

print(img_resize_tensor)

trans_resize_2=transforms.Resize((224,224))
trans_compose=transforms.Compose([trans_resize_2,tensor_trans])
# PIL --> resize --> PIL --> totensor --> tensor
# #compose()就是把两个参数功能整合，第一个参数是改变图像大小，第二个参数是转换类型，前者的输出类型与后者的输入类型必须匹配

img_resize_2=trans_compose(img)
writer.add_image("resize_image_2",img_resize_2)

trans_random=transforms.RandomResizedCrop(224,224)
img_resize_3=trans_random(img)
#RandomCrop()的使用

writer.close()

"""
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

###

train_set=torchvision.datasets.CIFAR10(root="./dataset",train=True,download=True)
test_set=torchvision.datasets.CIFAR10(root="./dataset",train=False,download=True)
print(test_set[0])
print(test_set.classes)
img,target=test_set[0]
print(img)
print(target)
print(test_set.classes[target])
img.show()
#标准数据集的下载、查看、使用

###

dataset的使用

dataset_transform=torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
])

train_set=torchvision.datasets.CIFAR10(root="./dataset",train=True,transform=dataset_transform,download=True)
test_set=torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=dataset_transform,download=True)

writer=SummaryWriter("p10")

for i in range(10):
    img,target=test_set[i]
    writer.add_image("test_set",img,i)

writer.close()

###

#使用dataloader
# 准备的测试数据集
test_dataset = torchvision.datasets.CIFAR10(root='./dataset',train=False,transform=torchvision.transforms.ToTensor())
# 加载测试集
test_loader = DataLoader(dataset=test_dataset,batch_size=64,shuffle=True,num_workers=0,drop_last=True)

writer=SummaryWriter("dataloader")
step=0
for data in test_loader:
    img,target=data
    writer.add_images("test_data",img,step)
    step+=1

writer.close()
"""
