import cv2
import os
import numpy as np

def calculate_score(hist, peaks):
    """
    计算直方图评分，增加峰值数量校验
    """
    # 新增：如果峰值不足2个，直接返回0分
    if len(peaks) < 2:
        return 0.0
    
    # 计算总面积
    s_all = np.sum(hist)
    if s_all == 0:  # 避免除以0
        return 0.0
    
    peak1 = peaks[0]
    peak2 = peaks[1]
    p1_pos, p1_val = peak1
    p2_pos, p2_val = peak2
    
    p1_left = max(0, p1_pos - 5)
    p1_right = min(255, p1_pos + 5)
    s1 = np.sum(hist[p1_left:p1_right+1])  # 最高峰下面积
    
    p2_left = max(0, p2_pos - 5)
    p2_right = min(255, p2_pos + 5)
    s2 = np.sum(hist[p2_left:p2_right+1])  # 第二峰下面积
    
    dis = abs(p1_pos - p2_pos)  # 两峰位置差
    min_pos = min(p1_pos, p2_pos)
    max_pos = max(p1_pos, p2_pos)
    
    # 提取两峰之间的直方图片段
    hist_between = hist[min_pos:max_pos+1]
    if len(hist_between) == 0:  # 避免空数组
        valley_val = 1e-6
    else:
        # 找谷底值（而非索引）
        valley_val = np.min(hist_between)
    
    # 避免谷底值为0
    valley_val = valley_val if valley_val != 0 else 1e-6
    
    # 计算评分，避免乘以0
    score = ((s1 + s2) / s_all) * dis * (p1_val / valley_val)
    return score

def get_initial_centers(pixels, k=2):
    """
    获取K-means初始中心
    """
    # 获得两个通道的直方图
    hist_G, _ = np.histogram(pixels[:, 0], bins=256, range=[0, 256])
    hist_b, _ = np.histogram(pixels[:, 1], bins=256, range=[0, 256])
    
    # 处理全0直方图（避免除以0）
    max_G = np.max(hist_G) if np.max(hist_G) != 0 else 1
    max_b = np.max(hist_b) if np.max(hist_b) != 0 else 1
    
    # 归一化
    hist_G = hist_G / max_G
    hist_b = hist_b / max_b
    
    # 找峰值（局部最大值）
    peaks_G = []
    for i in range(1, 255):
        if hist_G[i] > hist_G[i-1] and hist_G[i] > hist_G[i+1]:
            peaks_G.append((i, hist_G[i]))
    peaks_G.sort(key=lambda x: x[1], reverse=True)
    
    peaks_b = []
    for i in range(1, 255):
        if hist_b[i] > hist_b[i-1] and hist_b[i] > hist_b[i+1]:
            peaks_b.append((i, hist_b[i]))
    peaks_b.sort(key=lambda x: x[1], reverse=True)

    # 计算评分（已内置峰值数量校验）
    G_score = calculate_score(hist_G, peaks_G)
    b_score = calculate_score(hist_b, peaks_b)

    # 如果两个通道评分都为0（峰值不足），随机初始化
    if G_score <= 0 and b_score <= 0:
        initial_centers = []
        while len(initial_centers) < k:
            idx = np.random.randint(0, len(pixels))
            initial_centers.append(pixels[idx].tolist())
        return np.float32(initial_centers)

    if G_score >= b_score:
        if len(peaks_G) < 2:
            initial_centers = []
            while len(initial_centers) < k:
                idx = np.random.randint(0, len(pixels))
                initial_centers.append(pixels[idx].tolist())
            return np.float32(initial_centers)
        
        i_p1, _ = peaks_G[0]  # G通道最高峰
        i_p2, _ = peaks_G[1]  # G通道第二峰
        
        mask_p1 = (pixels[:, 0] == i_p1)
        if np.sum(mask_p1) > 0:
            i_p1_prime = np.mean(pixels[mask_p1, 1])
        else:
            i_p1_prime = np.mean(pixels[:, 1])
        
        mask_p2 = (pixels[:, 0] == i_p2)
        if np.sum(mask_p2) > 0:
            i_p2_prime = np.mean(pixels[mask_p2, 1])
        else:
            i_p2_prime = np.mean(pixels[:, 1])
        
        initial_centers = [
            [i_p1, i_p1_prime],
            [i_p2, i_p2_prime]
        ]
    else:
        if len(peaks_b) < 2:
            initial_centers = []
            while len(initial_centers) < k:
                idx = np.random.randint(0, len(pixels))
                initial_centers.append(pixels[idx].tolist())
            return np.float32(initial_centers)
        
        i_p1, _ = peaks_b[0]  # b通道最高峰
        i_p2, _ = peaks_b[1]  # b通道第二峰
        
        mask_p1 = (pixels[:, 1] == i_p1)
        if np.sum(mask_p1) > 0:
            i_p1_prime = np.mean(pixels[mask_p1, 0])
        else:
            i_p1_prime = np.mean(pixels[:, 0])
        
        mask_p2 = (pixels[:, 1] == i_p2)
        if np.sum(mask_p2) > 0:
            i_p2_prime = np.mean(pixels[mask_p2, 0])
        else:
            i_p2_prime = np.mean(pixels[:, 0])
        
        initial_centers = [
            [i_p1_prime, i_p1],
            [i_p2_prime, i_p2]
        ]
    return np.float32(initial_centers)

def get_tongue_coating_label(labels,masked_img,tongue_mask):
    # 从masked_img中提取舌体区域的RGB像素
    tongue_rgb = masked_img[tongue_mask == 255]  # 形状：(N, 3)，BGR格式
    tongue_r = tongue_rgb[:, 2].astype(np.float64)
    tongue_g = tongue_rgb[:, 1].astype(np.float64)
    tongue_b = tongue_rgb[:, 0].astype(np.float64)
    
    # 计算每个像素的R/(R+G+B)
    sum_rgb = tongue_r + tongue_g + tongue_b + 1e-6
    r_ratio = tongue_r / sum_rgb  # 舌苔的r_ratio更小，舌质更大
    
    # 按聚类标签分组计算r_ratio均值
    cluster_r_ratio = []
    for i in range(2):
        cluster_mask = (labels.flatten() == i)
        if np.sum(cluster_mask) == 0:
            cluster_r_ratio.append(0)
        else:
            # 对应聚类的R占比均值
            cluster_r_ratio.append(np.mean(r_ratio[cluster_mask]))
    
    coating_label = 0 if cluster_r_ratio[0] < cluster_r_ratio[1] else 1
    return coating_label

def Kmeans_main(masked_img, k=2):
    """
    改进K-means逻辑，确保输出的是舌苔掩码
    """
    # 提取G通道和b（lab空间）通道
    G = masked_img[:, :, 1]
    lab_img = cv2.cvtColor(masked_img, cv2.COLOR_BGR2Lab)
    _, _, b = cv2.split(lab_img)
    
    gray = cv2.cvtColor(masked_img, cv2.COLOR_BGR2GRAY)
    tongue_mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)[1]

    tongue_pixels_G = G[tongue_mask == 255].reshape(-1, 1)
    tongue_pixels_b = b[tongue_mask == 255].reshape(-1, 1)
    tongue_pixels = np.hstack([tongue_pixels_G, tongue_pixels_b])

    if len(tongue_pixels) == 0:
        raise ValueError("输入图片中未检测到舌体区域")

    initial_centers = get_initial_centers(tongue_pixels, k=k)

    flags = 0
    data = np.float32(tongue_pixels)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.5)
    _, labels, centers = cv2.kmeans(data, k, initial_centers, criteria, 10, flags)
    
    # 判断哪个标签对应舌苔
    coating_label = get_tongue_coating_label(labels,masked_img,tongue_mask)
    
    # 使用正确的舌苔标签生成掩码
    tongue_coating_pixels = (labels.flatten() == coating_label).astype(np.uint8) * 255
    coating_mask = np.zeros_like(tongue_mask)
    coating_mask[tongue_mask == 255] = tongue_coating_pixels

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    coating_mask = cv2.morphologyEx(coating_mask, cv2.MORPH_CLOSE, kernel)
    coating_mask = cv2.morphologyEx(coating_mask, cv2.MORPH_OPEN, kernel)
    return coating_mask

def get_highlight_mask(img, area_thresh=50, brightness_percentile=98):
    """
    高光区域提取
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if len(img.shape) == 2 else cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, tongue_mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    tongue_mask = cv2.threshold(tongue_mask, 127, 255, cv2.THRESH_BINARY)[1]
    v_tongue = v[tongue_mask == 255]
    if len(v_tongue) == 0:
        return np.zeros_like(v)
    v_thresh = np.percentile(v_tongue, brightness_percentile)
    s_tongue = s[tongue_mask == 255]
    s_thresh = np.percentile(s_tongue, 10)
    _, v_mask = cv2.threshold(v, v_thresh, 255, cv2.THRESH_BINARY)
    _, s_mask = cv2.threshold(s, s_thresh, 255, cv2.THRESH_BINARY_INV)
    highlight_mask = cv2.bitwise_and(v_mask, s_mask)
    highlight_mask = cv2.bitwise_and(highlight_mask, tongue_mask)
    contours, _ = cv2.findContours(highlight_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_highlight = np.zeros_like(highlight_mask)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < area_thresh:
            cv2.drawContours(final_highlight, [cnt], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    final_highlight = cv2.morphologyEx(final_highlight, cv2.MORPH_DILATE, kernel, iterations=1)
    return final_highlight

def batch_process_tongue_coat(raw_dir, mask_dir, output_dir):
    """
    批量处理舌象图片，分离舌苔
    """
    # 1. 创建输出文件夹（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出文件夹：{output_dir}")
    
    # 2. 获取原始图片列表
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    raw_files = [f for f in os.listdir(raw_dir) if os.path.splitext(f)[1].lower() in img_extensions]
    
    if len(raw_files) == 0:
        print("原始文件夹中未找到图片文件！")
        return
    
    # 3. 遍历每个图片处理
    for idx, filename in enumerate(raw_files):
        try:
            raw_path = os.path.join(raw_dir, filename)
            mask_filename = filename
            mask_path = os.path.join(mask_dir, mask_filename)
            
            # 检查mask文件是否存在
            if not os.path.exists(mask_path):
                print(f"跳过 {filename}：未找到对应的mask文件")
                continue
            
            # 读取图片
            img = cv2.imread(raw_path)
            mask = cv2.imread(mask_path)
            
            if img is None or mask is None:
                print(f"跳过 {filename}：图片读取失败")
                continue
            
            mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            _, mask_binary = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
            highlight_mask = get_highlight_mask(img)
            final_mask = cv2.bitwise_and(mask_binary, cv2.bitwise_not(highlight_mask))
            
            masked_img = cv2.bitwise_and(img, img, mask=final_mask)
            coating_mask = Kmeans_main(masked_img, k=2)

            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, coating_mask)
            
            print(f"处理完成 [{idx+1}/{len(raw_files)}]：{filename}")
        
        except Exception as e:
            print(f"处理失败 {filename}：{str(e)}")
            # 打印详细异常栈（方便调试）
            import traceback
            traceback.print_exc()
    
    print("\n批量处理完成！所有结果已保存到：", output_dir)



RAW_DIR = r"D:\TongueCoat\TongueImage\Raw"       # 原始舌象图片文件夹
MASK_DIR = r"D:\TongueCoat\TongueImage\Mask"     # 舌体掩码图片文件夹
OUTPUT_DIR = r"D:\TongueCoat\TongueImage\Coat"   # 舌苔结果保存文件夹
batch_process_tongue_coat(RAW_DIR, MASK_DIR, OUTPUT_DIR)

# img = cv2.imread(r"D:\TongueCoat\TongueImage\Raw\TE0000002.jpg" )
# mask = cv2.imread(r"D:\TongueCoat\TongueImage\Mask\TE0000002.jpg" )
# mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
# _, mask_binary = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
# highlight_mask = get_highlight_mask(img)
# mask = cv2.bitwise_and(mask_binary, cv2.bitwise_not(highlight_mask))

# masked_img = cv2.bitwise_and(img, img, mask=mask)
# coating_mask = Kmeans_main(masked_img, k=2)
# cv2.imwrite("./output.jpg", coating_mask)