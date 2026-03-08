import os
import cv2
import numpy as np
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
from model import UNet

def load_trained_model(model_path, device):
    """加载训练好的UNet模型"""
    model = UNet(n_channels=3, n_classes=1, bilinear=True).to(device)
    # 加载模型权重（兼容CPU/GPU）
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # 切换到评估模式
    return model

def preprocess_image(raw_img_path, tongue_mask_path, img_size=(224, 224)):
    """预处理图片：读取→应用舌体掩码→归一化"""
    # 读取原始图片和舌体掩码
    raw_img = cv2.imread(raw_img_path)
    tongue_mask = cv2.imread(tongue_mask_path, 0)
    
    if raw_img is None:
        raise ValueError(f"无法读取原始图片: {raw_img_path}")
    if tongue_mask is None:
        raise ValueError(f"无法读取舌体掩码: {tongue_mask_path}")
    
    # 应用舌体掩码
    _, tongue_mask_binary = cv2.threshold(tongue_mask, 127, 255, cv2.THRESH_BINARY)
    masked_img = cv2.bitwise_and(raw_img, raw_img, mask=tongue_mask_binary)
    
    # 预处理（和训练时一致）
    orig_h, orig_w = masked_img.shape[:2]
    img = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    
    # 归一化+转Tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(img).unsqueeze(0)  # [1, 3, H, W]
    
    return raw_img, masked_img, img_tensor, (orig_h, orig_w)

def predict_coating_mask(model, img_tensor, device, orig_size):
    """预测舌苔掩码并恢复原始尺寸"""
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        output = model(img_tensor)
        # 二值化+恢复原始尺寸
        pred_mask = (output > 0.5).cpu().numpy().squeeze()  # [H, W]
        pred_mask = cv2.resize(pred_mask.astype(np.uint8), 
                              (orig_size[1], orig_size[0]), 
                              interpolation=cv2.INTER_NEAREST) * 255
    return pred_mask

def visualize_and_save(raw_img, masked_img, pred_mask, save_dir, filename):
    """可视化并保存预测结果"""
    # 配置中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 绘制可视化图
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
    plt.imshow(pred_mask, cmap='gray')
    plt.title("预测舌苔掩码")
    plt.axis('off')
    
    # 保存结果
    os.makedirs(save_dir, exist_ok=True)
    pred_save_path = os.path.join(save_dir, f"pred_{filename}")
    vis_save_path = os.path.join(save_dir, f"vis_{filename}")
    
    cv2.imwrite(pred_save_path, pred_mask)
    plt.tight_layout()
    plt.savefig(vis_save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 预测掩码保存至: {pred_save_path}")
    print(f"✅ 可视化结果保存至: {vis_save_path}")

# -------------------------- 主函数（可直接运行） --------------------------
if __name__ == "__main__":
    # ====================== 配置参数（根据自己的路径修改） ======================
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {DEVICE}")
    
    # 关键配置
    IMG_SIZE = (224, 224)  # 必须和训练时一致
    BEST_FOLD = 6  # 你的最优折数（从fold_metrics.txt看，第6折Dice最高）
    MODEL_PATH = rf"D:\TongueCoat\TrainedModels\unet_tongue_coat_fold_{BEST_FOLD}.pth"
    
    # 待预测的图片路径（可替换成任意图片）
    RAW_IMG_PATH = r"D:\TongueCoat\TongueImage\Raw\TE0004005.jpg"  # 原始舌图
    TONGUE_MASK_PATH = r"D:\TongueCoat\TongueImage\Mask\TE0004005.jpg"  # 舌体掩码
    SAVE_DIR = r"D:\TongueCoat\Predictions"  # 预测结果保存目录

    # ====================== 执行预测 ======================
    try:
        # 1. 加载模型
        print("🔍 加载训练好的模型...")
        model = load_trained_model(MODEL_PATH, DEVICE)
        
        # 2. 预处理图片
        print("预处理图片...")
        raw_img, masked_img, img_tensor, orig_size = preprocess_image(
            RAW_IMG_PATH, TONGUE_MASK_PATH, IMG_SIZE
        )
        
        # 3. 预测舌苔掩码
        print("⚡ 执行预测...")
        pred_mask = predict_coating_mask(model, img_tensor, DEVICE, orig_size)
        
        # 4. 保存+可视化结果
        filename = os.path.basename(RAW_IMG_PATH)
        visualize_and_save(raw_img, masked_img, pred_mask, SAVE_DIR, filename)
        
        print("\n🎉 预测完成！")
        
    except Exception as e:
        print(f"❌ 预测出错: {str(e)}")