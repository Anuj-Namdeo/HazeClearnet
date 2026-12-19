import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class RESIDEDataset(Dataset):

    def __init__(self, hazy_dir, clear_dir, image_size=256):

        self.hazy_dir = hazy_dir
        self.clear_dir = clear_dir

        self.hazy_images = sorted(os.listdir(hazy_dir))

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.hazy_images)

    def __getitem__(self, idx):

        hazy_name = self.hazy_images[idx]

        hazy_path = os.path.join(self.hazy_dir, hazy_name)

        # =====================================================
        # FIX: extract ID correctly (robust)
        # Example:
        # 244_0.8_0.2.jpg → 244
        # =====================================================

        base_name = os.path.splitext(hazy_name)[0]
        image_id = base_name.split('_')[0]

        # try multiple extensions (very important)
        possible_exts = ['.jpg', '.png', '.jpeg']

        clear_path = None
        for ext in possible_exts:
            temp_path = os.path.join(self.clear_dir, image_id + ext)
            if os.path.exists(temp_path):
                clear_path = temp_path
                break

        # if not found → skip safely
        if clear_path is None:
            print(f"[WARNING] Missing GT for: {hazy_name} → expected {image_id}")
            return self.__getitem__((idx + 1) % len(self.hazy_images))

        # load images
        hazy = Image.open(hazy_path).convert('RGB')
        clear = Image.open(clear_path).convert('RGB')

        # transform
        hazy = self.transform(hazy)
        clear = self.transform(clear)

        return hazy, clear