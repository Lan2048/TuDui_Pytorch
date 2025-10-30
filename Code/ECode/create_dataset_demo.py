#如何创建数据集&如何读取图片
"""
from torch.utils.data import Dataset
from PIL import Image
import os

class MyDataset(Dataset):
    def __init__(self, root_dir, label_dir):
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.path=os.path.join(self.root_dir,self.label_dir)
        self.img_path=os.listdir(self.path)

    def __getitem__(self, index):
        img_name = self.img_path[index]
        img_item_path = os.path.join(self.root_dir, self.label_dir, img_name)
        img = Image.open(img_item_path)
        label=self.label_dir
        return img, label

    def __len__(self):
        return len(self.img_path)

root_dir=r"E:\Code\Pytorch\img\train"
ants_label_dir=r"ants"
bees_label_dir=r"bees"
antsDataset=MyDataset(root_dir,ants_label_dir)
beesDataset=MyDataset(root_dir,bees_label_dir)

img,label=antsDataset[0]
img.show()

train_dataset=antsDataset+beesDataset


以每张图片对应一个txt文件，txt里存储label信息的方式:
import os root_dir=r"E:\学完了学完了\PyTorch\土堆-Pytorch\Learn_torch\dataset\train"
 # 把原来的ants重命名为ants_image 
target_dir="ants_image" 
img_path=os.listdir(os.path.join(root_dir,target_dir)) 
label=target_dir.split('_')[0] # ants 
out_dir="ants_label" 

for i in img_path: 
    file_name=i.split('.jpg')[0] 
    with open(os.path.join(root_dir,out_dir,"{}.txt".format(file_name)),'w') as f: 
         f.write(label)
         
使用opencv打开图片
import cv2 
cv_img=cv2.imread(img_path)

###

from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image

writer=SummaryWriter('logs')

img_path=r"E:\Code\Pytorch\img\train\ants\0013035.jpg"
imgPIL=Image.open(img_path)
img_array=np.array(imgPIL)
#利用numpy.array()，把PIL类型的img变量转换为*numpy类型，使用add_image()

print(type(img_array))
print(img_array.shape)
writer.add_image('test',img_array,1,dataformats='HWC')


writer.close()
#打开tensorflow：tensorboard --logdir=logs --port=6007
"""

