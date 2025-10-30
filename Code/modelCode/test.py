import torchvision.transforms
from PIL import Image
from Code.modelCode.model import *
#加载图片
img_path= "../../img/test/Dog/img_2.png"
image=Image.open(img_path)
transform=torchvision.transforms.Compose([torchvision.transforms.Resize((32,32)),torchvision.transforms.ToTensor()])
image=transform(image)
image = torch.reshape(image,(1,3,32,32))
image=image.cuda()
#加载模型
model = torch.load(r"../../Elogs/model/tudui_9.pth", weights_only=False)
model.eval()
with torch.no_grad():
    output=model(image)
print(output)
print(output.argmax(1))