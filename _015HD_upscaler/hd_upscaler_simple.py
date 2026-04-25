"""
简化版图片高清化脚本 - 修复版
解决 model=None 导致的错误
"""

import cv2
import torch
import numpy as np
from pathlib import Path
import os
import sys
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="realesrgan") # 消除PyTorch 安全性警告

# ============================================
# 分辨率预设
# ============================================
RESOLUTION_PRESETS = {
    '1080p': 1080,
    '2k': 1440, '2K': 1440,
    '4k': 2160, '4K': 2160,
    '8k': 4320, '8K': 4320,
}

# ============================================
# 图片读写辅助函数（支持中文和特殊字符路径）
# ============================================
def cv2_imread(file_path):
    """
    读取图片（支持中文和特殊字符路径）
    
    Args:
        file_path: 图片路径
    
    Returns:
        图片数组，读取失败返回 None
    """
    try:
        # 使用 numpy 读取文件内容，再用 cv2 解码
        # 这种方式可以处理中文路径和特殊字符
        file_path = str(file_path)
        with open(file_path, 'rb') as f:
            img_array = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"  读取失败: {e}")
        return None


def cv2_imwrite(file_path, img, quality=95):
    """
    保存图片（支持中文和特殊字符路径）
    
    Args:
        file_path: 保存路径
        img: 图片数组
        quality: JPEG 质量 (1-100)
    
    Returns:
        是否保存成功
    """
    try:
        file_path = str(file_path)
        # 确保目录存在（处理空目录名的情况）
        dir_path = os.path.dirname(file_path)
        if dir_path:  # 只有当目录路径不为空时才创建
            os.makedirs(dir_path, exist_ok=True)
        
        # 根据扩展名选择编码参数
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.jpg', '.jpeg']:
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif ext == '.png':
            params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
        else:
            params = []
        
        # 编码并写入文件
        success, img_encoded = cv2.imencode(ext, img, params)
        if success:
            with open(file_path, 'wb') as f:
                f.write(img_encoded.tobytes())
            return True
        return False
    except Exception as e:
        print(f"  保存失败: {e}")
        return False

# ============================================
# 导入 RRDBNet（尝试多种路径）
# ============================================
def get_rrdbnet_model():
    """尝试多种方式导入 RRDBNet 模型"""
    
    # 方式1：GitHub 版 basicsr 路径
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        return RRDBNet
    except ImportError:
        pass
    
    # 方式2：PyPI 版 basicsr 路径
    try:
        from basicsr.archs.rrdbnet import RRDBNet
        return RRDBNet
    except ImportError:
        pass
    
    # 方式3：另一种可能路径
    try:
        from basicsr.models.archs.rrdbnet_arch import RRDBNet
        return RRDBNet
    except ImportError:
        pass
    
    # 方式4：手动定义（简化版）
    print("警告：无法导入 RRDBNet，尝试使用内置模型定义...")
    
    import torch.nn as nn
    
    class ResidualDenseBlock(nn.Module):
        """残差密集块"""
        def __init__(self, nf=64, gc=32):
            super(ResidualDenseBlock, self).__init__()
            self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
            self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
            self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        """残差残差密集块"""
        def __init__(self, nf, gc=32):
            super(RRDB, self).__init__()
            self.rdb1 = ResidualDenseBlock(nf, gc)
            self.rdb2 = ResidualDenseBlock(nf, gc)
            self.rdb3 = ResidualDenseBlock(nf, gc)

        def forward(self, x):
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        """RRDB 网络"""
        def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
            super(RRDBNet, self).__init__()
            self.scale = scale
            
            self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            
            # 上采样
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            fea = self.conv_first(x)
            body_fea = self.conv_body(self.body(fea))
            fea = fea + body_fea
            
            # 上采样
            fea = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))
            fea = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))
            
            out = self.conv_last(self.lrelu(self.conv_hr(fea)))
            return out
    
    return RRDBNet


# ============================================
# 下载模型文件
# ============================================
def download_model(model_name='RealESRGAN_x4plus'):
    """自动下载模型文件（支持多个镜像源）"""
    import urllib.request
    
    model_path = f'weights/{model_name}.pth'
    
    if os.path.exists(model_path):
        print(f"✓ 模型已存在: {model_path}")
        return model_path
    
    print(f"正在下载模型: {model_name}...")
    os.makedirs('weights', exist_ok=True)
    
    # 多个下载源（按优先级）
    urls = [
        f'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}.pth',
        f'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5/{model_name}.pth',
    ]
    
    for url in urls:
        try:
            print(f"尝试: {url[:60]}...")
            urllib.request.urlretrieve(url, model_path)
            print(f"✓ 模型下载完成: {model_path}")
            return model_path
        except Exception as e:
            print(f"✗ 下载失败: {e}")
            continue
    
    # 所有源都失败，提示手动下载
    print("\n" + "="*50)
    print("自动下载失败，请手动下载模型文件：")
    print(f"下载地址：https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}.pth")
    print(f"保存位置：{os.path.abspath(model_path)}")
    print("="*50)
    raise FileNotFoundError(f"模型文件不存在: {model_path}")


# ============================================
# 图片高清化类
# ============================================
class ImageUpscaler:
    """图片高清化处理器"""
    
    def __init__(self, use_gpu=True):
        from realesrgan import RealESRGANer
        
        self.device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        if self.device == 'cuda':
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("✓ 使用 CPU")
        
        # 自动下载模型
        model_path = download_model()
        
        # 获取 RRDBNet 模型类
        RRDBNet = get_rrdbnet_model()
        
        # 创建模型实例
        model = RRDBNet(
            num_in_ch=3, 
            num_out_ch=3, 
            num_feat=64, 
            num_block=23, 
            num_grow_ch=32, 
            scale=4
        )
        
        # 初始化 upsampler
        self.upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,  # 传入模型实例
            device=self.device
        )
        print("✓ 模型加载完成")
    
    def process(self, input_path, output_path, resolution='4k', quality=95):
        """处理单张图片"""
        if isinstance(resolution, str):
            target = RESOLUTION_PRESETS.get(resolution.lower(), 2160)
        else:
            target = resolution
        
        # 使用支持特殊字符路径的读取方式
        img = cv2_imread(input_path)
        if img is None:
            print(f"✗ 无法读取: {input_path}")
            return False, None
        
        h, w = img.shape[:2]
        scale = target / min(w, h)
        
        print(f"  {w}x{h} → 放大 {scale:.2f}x", end="")
        
        output, _ = self.upsampler.enhance(img, outscale=scale)
        
        # 使用支持特殊字符路径的保存方式
        cv2_imwrite(output_path, output, quality)
        
        print(f" → {output.shape[1]}x{output.shape[0]}")
        return True, (output.shape[1], output.shape[0])
    
    def batch_process(self, input_folder, output_folder, resolution='4k', overwrite=False):
        """批量处理文件夹"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        os.makedirs(output_folder, exist_ok=True)
        
        input_path = Path(input_folder)
        image_files = [f for f in input_path.rglob('*') if f.suffix.lower() in image_extensions]
        
        if not image_files:
            print(f"✗ 未找到图片: {input_folder}")
            return
        
        print(f"\n找到 {len(image_files)} 张图片，目标分辨率: {resolution}\n")
        
        success, skip, fail = 0, 0, 0
        
        for i, img_file in enumerate(image_files, 1):
            rel_path = img_file.relative_to(input_path)
            res_name = resolution if isinstance(resolution, str) else f"{resolution}p"
            output_name = f"{img_file.stem}_{res_name}{img_file.suffix}"
            output_path = Path(output_folder) / rel_path.parent / output_name
            
            if not overwrite and output_path.exists():
                print(f"[{i}/{len(image_files)}] 跳过: {img_file.name}")
                skip += 1
                continue
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            print(f"[{i}/{len(image_files)}] {img_file.name}", end="")
            ok, size = self.process(img_file, output_path, resolution)
            
            if ok:
                success += 1
            else:
                fail += 1
        
        print(f"\n{'='*50}")
        print(f"完成！成功: {success}, 跳过: {skip}, 失败: {fail}")


# ============================================
# 简单函数接口
# ============================================
def upscale_image(input_path, output_path, resolution='4k', quality=95):
    """
    简单的高清化函数
    
    Args:
        input_path: 输入图片路径
        output_path: 输出图片路径
        resolution: 目标分辨率 ('1080p', '2k', '4k', '8k')
        quality: JPEG 质量 (1-100)
    """
    upscaler = ImageUpscaler()
    return upscaler.process(input_path, output_path, resolution, quality)


# ============================================
# 主程序
# ============================================
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='图片高清化工具')
    parser.add_argument('--input', '-i', help='输入图片或文件夹')
    parser.add_argument('--output', '-o', help='输出图片或文件夹')
    parser.add_argument('--resolution', '-r', default='4k', 
                        choices=['1080p', '2k', '2K', '4k', '4K', '8k', '8K'],
                        help='目标分辨率')
    
    args = parser.parse_args()
    
    if args.input and args.output:
        upscaler = ImageUpscaler()
        
        if os.path.isdir(args.input):
            upscaler.batch_process(args.input, args.output, args.resolution)
        else:
            upscaler.process(args.input, args.output, args.resolution)
    else:
        print("用法: python hd_upscaler_simple.py -i 输入路径 -o 输出路径 -r 4k")
        print("示例: python hd_upscaler_simple.py -i ./input -o ./output -r 4k")
