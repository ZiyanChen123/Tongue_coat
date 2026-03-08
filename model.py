import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

# -------------------------- 1. UNet核心模块 --------------------------
class DoubleConv(nn.Module):
    """UNet基本模块：两次卷积+BN+ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """下采样模块：MaxPool + DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """上采样模块：上采样 + 拼接 + DoubleConv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        # 上采样方式：双线性插值（轻量）或转置卷积（精度稍高）
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels//2, in_channels//2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 处理尺寸不匹配问题（下采样/上采样可能导致的尺寸偏差）
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX//2, diffX - diffX//2, diffY//2, diffY - diffY//2])
        x = torch.cat([x2, x1], dim=1)  # 拼接编码器特征
        return self.conv(x)

class OutConv(nn.Module):
    """输出层：1x1卷积降维到1通道"""
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    """轻量级UNet"""
    def __init__(self, n_channels=3, n_classes=1, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return torch.sigmoid(logits)  # 输出0-1概率值

# -------------------------- 2. 数据集类 --------------------------
class TongueCoatDataset(Dataset):
    def __init__(self, 
                 raw_img_dir,       # 原始舌图文件夹
                 tongue_mask_dir,   # 舌体掩码文件夹
                 coat_mask_dir,     # 舌苔掩码标注文件夹
                 img_size=(224, 224),
                 transform=None):   # 新增：数据增强参数
        super().__init__()
        self.raw_img_dir = raw_img_dir
        self.tongue_mask_dir = tongue_mask_dir
        self.coat_mask_dir = coat_mask_dir
        self.img_size = img_size
        self.transform = transform  # 保存增强策略

        # 过滤有效文件：
        self.img_ext = ['.jpg', '.jpeg', '.png', '.bmp']
        self.file_list = []
        
        for f in os.listdir(raw_img_dir):
            if os.path.splitext(f)[1].lower() not in self.img_ext:
                continue
            # 检查舌体掩码和舌苔掩码是否存在
            tongue_mask_path = os.path.join(tongue_mask_dir, f)
            coat_mask_path = os.path.join(coat_mask_dir, f)
            if os.path.exists(tongue_mask_path) and os.path.exists(coat_mask_path):
                self.file_list.append(f)
        print(f"数据集加载完成：共找到 {len(self.file_list)} 个有效样本")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        raw_img_path = os.path.join(self.raw_img_dir, filename)
        tongue_mask_path = os.path.join(self.tongue_mask_dir, filename)
        coat_mask_path = os.path.join(self.coat_mask_dir, filename)
        
        raw_img = cv2.imread(raw_img_path)
        tongue_mask = cv2.imread(tongue_mask_path, 0)
        coat_mask = cv2.imread(coat_mask_path, 0)
        
        if raw_img is None or tongue_mask is None or coat_mask is None:
            raise ValueError(f"文件读取失败：{filename}")
        
        # 应用舌体掩码
        _, tongue_mask_binary = cv2.threshold(tongue_mask, 127, 255, cv2.THRESH_BINARY)
        masked_img = cv2.bitwise_and(raw_img, raw_img, mask=tongue_mask_binary)

        # 调整尺寸
        masked_img = cv2.resize(masked_img, self.img_size)
        coat_mask = cv2.resize(coat_mask, self.img_size)
        
        # 转换为RGB（albumentations默认处理RGB）
        masked_img = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)
        # 掩码二值化
        coat_mask = (coat_mask > 127).astype(np.float32)
        
        # 应用数据增强
        if self.transform:
            augmented = self.transform(image=masked_img, mask=coat_mask)
            masked_img = augmented['image']
            coat_mask = augmented['mask']
            # 关键修复：修正维度判断逻辑（ToTensorV2后mask是[H,W]，dim=2）
            if coat_mask.dim() == 2:  # [H, W] -> [1, H, W]
                coat_mask = coat_mask.unsqueeze(0)
        else:
            # 无增强时的基础转换
            masked_img = transforms.ToTensor()(masked_img)
            masked_img = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                             std=[0.229, 0.224, 0.225])(masked_img)
            coat_mask = torch.from_numpy(coat_mask).unsqueeze(0)  # 强制添加通道维度

        return masked_img, coat_mask

# -------------------------- 3. 损失函数（Dice+BCELoss） --------------------------
class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        # 关键修复：将targets扩展通道维度，与inputs维度匹配
        if targets.dim() == 3:  # 如果targets是[B, H, W]
            targets = targets.unsqueeze(1)  # 转为[B, 1, H, W]
        
        # BCE Loss（现在维度匹配）
        bce_loss = nn.BCELoss()(inputs, targets)
        
        # Dice Loss（展平计算，不影响维度）
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice_loss = 1 - (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)
        
        # 融合损失
        return bce_loss + dice_loss

# -------------------------- 4. 训练函数 --------------------------
def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=50, save_path='unet_tongue_coat.pth'):
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            # 前向传播
            outputs = model(imgs)
            loss = criterion(outputs, masks)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * imgs.size(0)

        # 计算平均损失
        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Epoch {epoch+1}: 保存最优模型，验证损失={val_loss:.4f}")

        print(f"Epoch {epoch+1}/{num_epochs} | 训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f}")

    # 绘制损失曲线
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(f'{os.path.dirname(save_path)}/loss_curve_fold_{os.path.basename(save_path).split("_")[-1].split(".")[0]}.png')
    plt.close()  # 关闭画布，避免内存泄漏

    return model

def calculate_dice_coefficient(pred, target, smooth=1e-6):
    """计算Dice系数（分割任务核心评估指标）"""
    # 确保target和pred维度一致
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice.item()

# -------------------------- 5. 预测函数（适配单张masked_img） --------------------------
def predict_coating_mask(model, masked_img, img_size=(256, 256), device='cuda'):
    """
    输入masked_img，输出coating_mask
    Args:
        model: 训练好的UNet模型
        masked_img: cv2读取的BGR格式图片（舌体掩码后的图片）
        img_size: 模型输入尺寸
        device: 推理设备
    Returns:
        coating_mask: 二值掩码（uint8，255=舌苔，0=舌质）
    """
    model.eval()
    # 1. 预处理
    img = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = masked_img.shape[:2]
    img = cv2.resize(img, img_size)
    # 归一化+转Tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = transform(img).unsqueeze(0).to(device)  # (1, 3, H, W)

    # 2. 推理
    with torch.no_grad():
        output = model(img)
        # 转为二值图
        output = (output > 0.5).cpu().numpy().squeeze()  # (H, W)
        # 恢复原始尺寸
        output = cv2.resize(output.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) * 255

    return output

# -------------------------- 6. 主函数（训练+预测示例） --------------------------
if __name__ == "__main__":
    # 配置参数
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {DEVICE}")
    
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 50
    N_FOLDS = 10
    SEED = 42

    RAW_DIR = r"D:\TongueCoat\TongueImage\Raw"          # 原始舌象图片文件夹
    MASK_DIR = r"D:\TongueCoat\TongueImage\Mask"        # 舌体掩码图片文件夹
    COAT_MASK_DIR = r"D:\TongueCoat\TongueImage\Coat"   # 舌苔掩码图片文件夹
    SAVE_ROOT = r"D:\TongueCoat\TrainedModels"          # 模型保存根目录
    PREDICT_OUTPUT_DIR = r"D:\TongueCoat\Predictions"   # 预测结果保存目录

    os.makedirs(SAVE_ROOT, exist_ok=True)
    os.makedirs(PREDICT_OUTPUT_DIR, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True  # 保证卷积算法确定性
        torch.backends.cudnn.benchmark = False     # 关闭benchmark，避免随机性

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2, brightness_limit=0.1, contrast_limit=0.1),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    # ====================== 3. 加载完整数据集 ======================
    full_dataset = TongueCoatDataset(
        raw_img_dir=RAW_DIR,
        tongue_mask_dir=MASK_DIR,
        coat_mask_dir=COAT_MASK_DIR,
        img_size=IMG_SIZE,
        transform=None
    )
    
    # 检查数据集是否为空
    if len(full_dataset) == 0:
        raise ValueError("数据集为空！请检查文件路径是否正确，或掩码文件是否存在")
    
    # ====================== 4. 十折交叉训练 ======================
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_metrics = []  # 保存每折的验证Dice和损失
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(full_dataset.file_list)):
        print(f"\n====================== 开始训练第 {fold+1}/{N_FOLDS} 折 ======================")
        
        # 按索引分割数据集
        train_subset = torch.utils.data.Subset(full_dataset, train_idx)
        val_subset = torch.utils.data.Subset(full_dataset, val_idx)
        
        # 为子集设置不同的增强策略
        train_subset.dataset.transform = train_transform
        val_subset.dataset.transform = val_transform
        
        # 创建DataLoader
        train_loader = DataLoader(
            train_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
            drop_last=False
        )
        
        # 初始化模型、损失函数、优化器
        model = UNet(n_channels=3, n_classes=1, bilinear=True).to(DEVICE)
        criterion = DiceBCELoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)  # 添加权重衰减
        
        # 训练当前折的模型
        fold_save_path = os.path.join(SAVE_ROOT, f"unet_tongue_coat_fold_{fold+1}.pth")
        trained_model = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=DEVICE,
            num_epochs=NUM_EPOCHS,
            save_path=fold_save_path
        )
        
        # 评估当前折的模型（计算验证集Dice系数）
        print(f"\n评估第 {fold+1} 折模型...")
        trained_model.eval()
        val_dice = 0.0
        val_loss = 0.0
        sample_count = 0
        
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(DEVICE)
                masks = masks.to(DEVICE)
                outputs = trained_model(imgs)
                
                # 计算损失
                loss = criterion(outputs, masks)
                val_loss += loss.item() * imgs.size(0)
                
                # 计算Dice系数（阈值0.5二值化）
                pred_masks = (outputs > 0.5).float()
                dice = calculate_dice_coefficient(pred_masks, masks)
                val_dice += dice * imgs.size(0)
                sample_count += imgs.size(0)
        
        # 计算平均指标（修复：用实际样本数计算，避免空批次问题）
        avg_val_loss = val_loss / sample_count if sample_count > 0 else 0.0
        avg_val_dice = val_dice / sample_count if sample_count > 0 else 0.0
        fold_metrics.append({
            "fold": fold+1,
            "val_loss": avg_val_loss,
            "val_dice": avg_val_dice
        })
        
        print(f"第 {fold+1} 折 - 验证损失: {avg_val_loss:.4f} | 验证Dice系数: {avg_val_dice:.4f}")
        
        # 清理显存
        del model, trained_model, train_loader, val_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # ====================== 5. 十折结果汇总 ======================
    print("\n====================== 十折交叉验证结果汇总 ======================")
    # 过滤空值
    valid_metrics = [m for m in fold_metrics if m['val_loss'] > 0]
    if len(valid_metrics) == 0:
        print("无有效评估结果！")
    else:
        avg_total_loss = np.mean([m["val_loss"] for m in valid_metrics])
        avg_total_dice = np.mean([m["val_dice"] for m in valid_metrics])
        std_dice = np.std([m["val_dice"] for m in valid_metrics])
        
        for metric in fold_metrics:
            print(f"第 {metric['fold']} 折 - Dice: {metric['val_dice']:.4f}, Loss: {metric['val_loss']:.4f}")
        
        print(f"\n平均验证损失: {avg_total_loss:.4f}")
        print(f"平均Dice系数: {avg_total_dice:.4f} (标准差: {std_dice:.4f})")
        
        # 保存结果到文件
        with open(os.path.join(SAVE_ROOT, "fold_metrics.txt"), "w", encoding="utf-8") as f:
            f.write("折数\t验证损失\tDice系数\n")
            for m in fold_metrics:
                f.write(f"{m['fold']}\t{m['val_loss']:.4f}\t{m['val_dice']:.4f}\n")
            f.write(f"\n平均验证损失: {avg_total_loss:.4f}\n")
            f.write(f"平均Dice系数: {avg_total_dice:.4f} (标准差: {std_dice:.4f})\n")
    
    # ====================== 6. 预测示例（使用最优模型） ======================
    if len(valid_metrics) > 0:
        print("\n====================== 开始预测示例 ======================")
        # 选择Dice最高的模型作为最优模型
        best_fold = max(valid_metrics, key=lambda x: x["val_dice"])
        best_model_path = os.path.join(SAVE_ROOT, f"unet_tongue_coat_fold_{best_fold['fold']}.pth")
        
        # 加载最优模型
        best_model = UNet(n_channels=3, n_classes=1, bilinear=True).to(DEVICE)
        best_model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
        best_model.eval()
        
        # 选择第一个样本做预测示例
        sample_filename = full_dataset.file_list[0]
        sample_raw_path = os.path.join(RAW_DIR, sample_filename)
        sample_tongue_mask_path = os.path.join(MASK_DIR, sample_filename)
        
        # 读取并预处理图片
        raw_img = cv2.imread(sample_raw_path)
        tongue_mask = cv2.imread(sample_tongue_mask_path, 0)
        
        # 检查图片读取是否成功
        if raw_img is None:
            raise ValueError(f"无法读取原始图片: {sample_raw_path}")
        if tongue_mask is None:
            raise ValueError(f"无法读取舌体掩码: {sample_tongue_mask_path}")
        
        _, tongue_mask_binary = cv2.threshold(tongue_mask, 127, 255, cv2.THRESH_BINARY)
        masked_img = cv2.bitwise_and(raw_img, raw_img, mask=tongue_mask_binary)
        
        # 预测舌苔掩码
        coat_mask_pred = predict_coating_mask(
            model=best_model,
            masked_img=masked_img,
            img_size=IMG_SIZE,
            device=DEVICE
        )
        
        # 保存预测结果
        pred_save_path = os.path.join(PREDICT_OUTPUT_DIR, f"pred_{sample_filename}")
        cv2.imwrite(pred_save_path, coat_mask_pred)
        print(f"预测结果已保存至: {pred_save_path}")
        
        # 可视化结果
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.imshow(cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB))
        plt.title("原始舌图")
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB))
        plt.title("舌体掩码后图片")
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(coat_mask_pred, cmap='gray')
        plt.title("预测的舌苔掩码")
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(PREDICT_OUTPUT_DIR, "pred_example.png"))
        plt.show()
    
    print("\n所有训练和预测完成！")