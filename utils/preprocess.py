import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def transform_image(image):
    image = transform(image).unsqueeze(0)
    return image