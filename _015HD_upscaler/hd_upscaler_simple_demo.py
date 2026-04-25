from hd_upscaler_simple import ImageUpscaler

# 初始化（模型只加载一次）
upscaler = ImageUpscaler()

upscaler = ImageUpscaler(tile_size=512)
# # 显存不足时减小 tile_size
# upscaler = ImageUpscaler(tile_size=256)
# # 使用 CPU处理图片
# upscaler = ImageUpscaler(use_gpu=False)

# 处理单张图片
upscaler.process('白底图_cleanup.jpg', 'output_4k.jpg', resolution='4k')

# 批量处理文件夹
# upscaler.batch_process('./待处理', './高清图', resolution='4k')