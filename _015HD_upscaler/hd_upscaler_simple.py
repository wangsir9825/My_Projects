"""
简化版图片高清化脚本
"""

import cv2
import torch
import numpy as np
from pathlib import Path
import os
import sys
import gc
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
    
    def __init__(self, use_gpu=True, tile_size=512, tile_pad=10):
        """
        Args:
            use_gpu: 是否使用 GPU
            tile_size: 分块大小（默认 512，显存不足可设为 256）
            tile_pad: 分块边缘填充（处理边界过渡）
        """
        from realesrgan import RealESRGANer
        
        self.device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        if self.device == 'cuda':
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            # 显示可用显存
            free_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✓ 显存: {free_mem:.1f} GiB")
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
        
        # 初始化 upsampler（关键：添加 tile_size）
        self.upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,
            tile=tile_size,        # 分块大小
            tile_pad=tile_pad,     # 边缘填充
            pre_pad=0,
            half=False,            # FP16 可能导致精度问题，保持 FP32
            device=self.device
        )
        print(f"✓ 模型加载完成 (tile_size={tile_size})")
    
    def process(self, input_path, output_path, resolution='4k', quality=95):
        """处理单张图片"""
        if isinstance(resolution, str):
            target = RESOLUTION_PRESETS.get(resolution.lower(), 2160)
        else:
            target = resolution
        
        # 读取图片，使用支持特殊字符路径的读取方式
        img = cv2_imread(input_path)
        if img is None:
            print(f"✗ 无法读取: {input_path}")
            return False, None
        
        h, w = img.shape[:2]
        
        # 计算放大倍数
        scale = target / min(w, h)
        
        # 安全检查：限制最大输出尺寸
        max_output_size = 8000  # 最大 8000 像素
        if min(w, h) * scale > max_output_size:
            scale = max_output_size / min(w, h)
            print(f"  警告：输出尺寸过大，已限制为 {max_output_size}px")
        
        output_h = int(h * scale)
        output_w = int(w * scale)
        
        print(f"  {w}x{h} → 放大 {scale:.2f}x → {output_w}x{output_h}", end="")
        
        try:
            # 执行放大
            output, _ = self.upsampler.enhance(img, outscale=scale)
            
            # 保存图片
            cv2_imwrite(output_path, output, quality)
            
            print(f" ✓")
            
            # 清理 GPU 缓存
            if self.device == 'cuda':
                torch.cuda.empty_cache()
                gc.collect()
            
            return True, (output.shape[1], output.shape[0])
            
        except torch.cuda.OutOfMemoryError:
            print(f"\n✗ 显存不足！")
            print(f"  建议：减小 tile_size 参数（当前 512，可改为 256）")
            print(f"  或者使用 CPU 模式：ImageUpscaler(use_gpu=False)")
            
            # 清理缓存
            if self.device == 'cuda':
                torch.cuda.empty_cache()
                gc.collect()
            
            return False, None
            
        except Exception as e:
            print(f"\n✗ 处理失败: {e}")
            return False, None
    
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
def upscale_image(input_path, output_path, resolution='4k', quality=95, tile_size=512):
    """
    简单的高清化函数
    
    Args:
        input_path: 输入图片路径
        output_path: 输出图片路径
        resolution: 目标分辨率 ('1080p', '2k', '4k', '8k')
        quality: JPEG 质量 (1-100)
        tile_size: 分块大小（显存不足时减小此值）
    """
    upscaler = ImageUpscaler(tile_size=tile_size)
    return upscaler.process(input_path, output_path, resolution, quality)


# ============================================
# 主程序
# ============================================
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='图片高清化工具')
    parser.add_argument('-i', '--input', required=True, help='输入图片或文件夹')
    parser.add_argument('-o', '--output', required=True, help='输出图片或文件夹')
    parser.add_argument('-r', '--resolution', default='4k', help='目标分辨率 (1080p/2k/4k/8k)')
    parser.add_argument('-t', '--tile-size', type=int, default=512, help='分块大小（显存不足时减小）')
    parser.add_argument('--cpu', action='store_true', help='使用 CPU 模式')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    upscaler = ImageUpscaler(
        use_gpu=not args.cpu,
        tile_size=args.tile_size
    )
    
    if input_path.is_file():
        upscaler.process(args.input, args.output, args.resolution)
    else:
        upscaler.batch_process(args.input, args.output, args.resolution)
