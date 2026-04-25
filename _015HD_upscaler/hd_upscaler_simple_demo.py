from hd_upscaler_simple import ImageUpscaler

# 初始化（模型只加载一次）
upscaler = ImageUpscaler()

# 处理单张图片
upscaler.process('input.jpg', 'output_4k.jpg', resolution='4k')

# 批量处理文件夹
# upscaler.batch_process('./待处理', './高清图', resolution='4k')